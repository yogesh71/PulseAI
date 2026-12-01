from pathlib import Path

import numpy as np
import pytest
from scipy.signal import resample_poly
import torch
from streamlit.testing.v1 import AppTest

from pulseai.rhythm.inference import classify, inspect_recording, load_checkpoint
from pulseai.rhythm.model import LABELS, MODEL_VERSION, RhythmCNN, recording_batch
from pulseai.rhythm.preprocess import Preprocessing, preprocess
from pulseai.rhythm.uploads import read_upload

ROOT = Path(__file__).resolve().parents[1]


def test_standard_csv_auto_detects_millivolts_and_sample_rate():
    upload = read_upload(b"time_ms,ecg_uV\n0,500\n2,-100\n4,100\n")
    assert upload.rate == 500 and upload.unit == "uv"
    np.testing.assert_allclose(upload.millivolts(), [0.5, -0.1, 0.1])


def test_standard_csv_supports_manual_settings_and_iso_time():
    upload = read_upload(b"ecg\n0.25\n0.50\n")
    assert upload.rate is None and upload.unit is None
    np.testing.assert_allclose(upload.millivolts("v"), [250, 500])
    timed = read_upload(b"timestamp,Lead I (mV)\n2026-01-01T00:00:00.000Z,1\n2026-01-01T00:00:00.004Z,2\n")
    assert timed.rate == 250


@pytest.mark.parametrize("data", [
    b"%PDF-1.4", b"PK\x03\x04", b"BPM\n70\n72\n",
    b"time,ecg\n0,1\n0.004,2\n0.02,3\n", b"ecg_mv\n1\nnan\n",
    b"ecg,voltage_mv\n1,2\n3,4\n", b"time_s,ecg_mv\n0,1\n3,2\n",
])
def test_invalid_csv_formats_fail_with_value_error(data):
    with pytest.raises(ValueError):
        read_upload(data)


def test_apple_csv_reads_unit_rate_and_decimal_comma():
    data = "Name,Private Name\nSample Rate,512 hertz\nLead,Lead I\nUnit,µV\n\n"
    apple = read_upload((data + "125,5\n-25,5\n" * 2048).encode())
    assert apple.apple and apple.rate == 512
    np.testing.assert_allclose(apple.millivolts()[:2], [0.1255, -0.0255])


def test_preprocessing_crops_only_model_input_and_preserves_viewer_length():
    config = Preprocessing()
    rate = 512
    raw = np.sin(2 * np.pi * 4 * np.arange(65 * rate) / rate)
    filtered, features = preprocess(raw, rate, config)
    assert len(filtered) == 65 * config.rate
    assert features.shape == (60 * config.rate,)
    assert features.mean() == pytest.approx(0, abs=1e-6)
    assert features.std() == pytest.approx(1, abs=1e-6)


def test_preprocessing_removes_high_frequency_before_it_can_alias():
    rate = 512
    x = np.arange(12 * rate) / rate
    passband = np.sin(2 * np.pi * 10 * x)
    high = np.sin(2 * np.pi * 249 * x)
    y, _ = preprocess(passband, rate, Preprocessing())
    z, _ = preprocess(passband + high, rate, Preprocessing())
    np.testing.assert_allclose(y[300:-300], z[300:-300], atol=.01)


@pytest.mark.parametrize("samples,rate", [
    (np.zeros(50), 300), (np.zeros(3000), 50), (np.full(3000, np.nan), 300),
    (np.full(3000, 1e6), 300),
])
def test_invalid_waveforms_are_rejected(samples, rate):
    with pytest.raises(ValueError):
        preprocess(samples, rate, Preprocessing())


def test_cnn_shapes_and_batch_padding_mask():
    model = RhythmCNN().eval()
    a, b = torch.randn(2400), torch.randn(3000)
    batch = recording_batch([a, b])
    with torch.no_grad():
        result = model(*batch)
        standalone = model(*recording_batch([a]))[0]
    assert result.shape == (2, 4)
    torch.testing.assert_close(result[0], standalone)


def test_flat_trace_withholds_estimate_and_classification():
    inspection = inspect_recording(np.zeros(3000), 300, Preprocessing())
    assert inspection.heart_rate is None and inspection.quality == "Insufficient signal"
    with pytest.raises(ValueError, match="variation"):
        classify(RhythmCNN(), inspection)


def test_checkpoint_rejects_incompatible_mapping(tmp_path):
    path = tmp_path / "weights.pt"
    torch.save({"version": MODEL_VERSION, "labels": LABELS[::-1]}, path)
    with pytest.raises(ValueError, match="incompatible"):
        load_checkpoint(path)


def test_classifier_preserves_label_order():
    recording = read_upload((ROOT / "samples/sample_afib.csv").read_bytes())
    signal = resample_poly(recording.millivolts(), 64, 45)
    config = Preprocessing()
    inspection = inspect_recording(signal, 512, config)
    model = RhythmCNN().eval()
    with torch.no_grad():
        model.head[-1].weight.zero_()
        model.head[-1].bias.copy_(torch.tensor([0., 2., 0., 0.]))
    label, scores = classify(model, inspection)
    assert label == "A" and tuple(scores) == LABELS and sum(scores.values()) == pytest.approx(1)


def test_dashboard_starts_with_upload_and_without_training_ui():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception
    assert app.get("button_group")[0].value == "Upload Your ECG"
    assert not app.tabs
    assert app.get("file_uploader")


@pytest.mark.skipif(not (ROOT / "artifacts/rhythm_model.pt").is_file(), reason="Train the rhythm checkpoint first.")
def test_bundled_sample_analyzes_and_offers_report():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.get("button_group")[0].set_value("Try Sample ECG").run()
    assert not app.error
    assert len(app.metric) == 4
    assert not app.button[0].disabled
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert any("Normal Rhythm Pattern" in h.value for h in app.markdown)
    assert app.get("download_button")[0].proto.label == "Download ECG Report"


def test_jittered_timestamps_are_regularized_before_resampling():
    upload = read_upload(b"time_ms,ecg_mv\n0,0\n3.96,3.96\n8.04,8.04\n12,12\n")
    assert upload.rate == 250 and upload.timestamps_aligned
    np.testing.assert_allclose(upload.samples, [0, 4, 8, 12])


def test_fractional_rate_with_unity_approximation_keeps_target_clock():
    rate = 299.95
    raw = np.sin(2 * np.pi * 4 * np.arange(18000) / rate)
    filtered, _ = preprocess(raw, rate, Preprocessing())
    assert len(filtered) == 18004
    expected = np.sin(2 * np.pi * 4 * np.arange(len(filtered)) / 300)
    reference, _ = preprocess(expected, 300, Preprocessing())
    np.testing.assert_allclose(filtered[900:-900], reference[900:-900], atol=0.002)


def test_apple_export_accepts_reordered_headers_and_utf16_semicolon():
    text = '"Unit";"µV"\nRecorded Date;2025-01-01\nLead;Lead I\nSample Rate;512 hertz\nLead I (µV)\n'
    upload = read_upload((text + "125,5\n-25,5\n" * 2048 + "\n").encode("utf-16"))
    assert upload.apple and upload.rate == 512
    np.testing.assert_allclose(upload.millivolts()[:2], [0.1255, -0.0255])


def test_corrupt_apple_sample_rows_are_not_silently_skipped():
    header = "Sample Rate;512 hertz\nLead;Lead I\nUnit;µV\n"
    with pytest.raises(ValueError, match="Invalid waveform"):
        read_upload((header + "125,5;extra\n" + "1\n" * 2048).encode())


def test_inference_screening_checks_the_classified_segment():
    recording = read_upload((ROOT / "samples/sample_normal.csv").read_bytes())
    raw = np.concatenate((np.zeros(int(65 * recording.rate)), recording.millivolts()))
    inspection = inspect_recording(raw, recording.rate, Preprocessing())
    assert inspection.quality == "Insufficient signal"
    assert inspection.heart_rate is None and len(inspection.filtered) == len(raw)


def test_model_rejects_nonfinite_scores():
    recording = read_upload((ROOT / "samples/sample_normal.csv").read_bytes())
    inspection = inspect_recording(recording.millivolts(), recording.rate, Preprocessing())
    with pytest.raises(ValueError, match="valid rhythm scores"):
        classify(lambda *_: torch.tensor([[1., float("nan"), 0., 0.]]), inspection)


@pytest.mark.skipif(not (ROOT / "artifacts/rhythm_model.pt").is_file(), reason="Train the rhythm checkpoint first.")
def test_pdf_failure_leaves_the_prediction_visible(monkeypatch):
    from reportlab.platypus import SimpleDocTemplate
    from reportlab.platypus.doctemplate import LayoutError

    def broken_pdf(*args, **kwargs):
        raise LayoutError("simulated PDF layout error")

    monkeypatch.setattr(SimpleDocTemplate, "build", broken_pdf)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.get("button_group")[0].set_value("Try Sample ECG").run()
    app.button[0].click().run()
    assert not app.exception
    assert any("Normal Rhythm Pattern" in h.value for h in app.markdown)
    assert not app.get("download_button")
    assert any("PDF generation failed" in item.value for item in app.warning)


def test_sample_switch_and_upload_reset_clear_previous_result():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.get("button_group")[0].set_value("Try Sample ECG").run()
    assert not app.get("file_uploader") and not app.number_input
    app.button[0].click().run()
    assert app.get("download_button")
    app.selectbox[0].set_value("Atrial fibrillation · A00027").run()
    assert not app.get("download_button")
    assert "rhythm_result" not in app.session_state.filtered_state
    app.button[0].click().run()
    assert app.get("download_button")
    app.get("button_group")[0].set_value("Upload Your ECG").run()
    assert app.get("file_uploader") and not app.get("plotly_chart")
    assert not app.get("download_button")
    app.get("button_group")[0].set_value("Try Sample ECG").run()
    assert not app.get("download_button")
    app.button[0].click().run()
    next(button for button in app.button if button.label == "Upload New ECG").click().run()
    assert not app.exception
    assert app.get("button_group")[0].value == "Upload Your ECG"
    assert "ecg_upload_1" in app.session_state.filtered_state
    assert not app.get("plotly_chart") and not app.get("download_button")

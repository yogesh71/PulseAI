"""Wearable parser, guidance and upload-to-report regressions."""

from io import BytesIO
import os
from pathlib import Path

import numpy as np
import pdfplumber
import pytest
from reportlab.pdfgen import canvas
import streamlit as st
from streamlit.testing.v1 import AppTest

from pulseai.parsers.registry import detect_upload, standardize_csv
from pulseai.reporting.interpretation import FINDINGS, interpret
from pulseai.reporting.pdf_generator import make_report

ROOT = Path(__file__).resolve().parents[1]


def text_pdf(*lines):
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer)
    for index, line in enumerate(lines):
        pdf.drawString(45, 750 - 18 * index, line)
    pdf.save()
    return buffer.getvalue()


def vector_fixture():
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=(792, 612))
    pdf.drawString(40, 550, "ECG Apple Watch recorded on Feb 1, 2024 at 1:52 PM")
    pdf.drawString(40, 530, "Sinus Rhythm - 72 BPM Average")
    pdf.drawString(40, 40, "25 mm/s, 10 mm/mV, Lead I, 512 Hz")
    scale = 10 * 72 / 25.4
    step = 25 * 72 / 25.4 / 512
    expected = []
    for strip, baseline in enumerate((345, 240, 135)):
        pdf.setStrokeGray(.85)
        for x in np.arange(40, 750, 2.835):
            pdf.line(float(x), baseline - 42, float(x), baseline + 42)
        if strip == 0:
            pdf.setStrokeGray(.4)
            p = pdf.beginPath()
            p.moveTo(40, baseline)
            for x, y in [(45, baseline), (45, baseline + scale), (59, baseline + scale),
                         (59, baseline), (65, baseline)]:
                p.lineTo(x, y)
            pdf.drawPath(p)
        n = np.arange(186 if strip == 0 else 0, 5120)
        volts = .4 * np.sin(2 * np.pi * (n / 512 + strip * 10))
        expected.extend(volts)
        pdf.setStrokeColorRGB(.80, .04, .12)
        p = pdf.beginPath()
        for index, (x, v) in enumerate(zip(40 + n * step, volts)):
            (p.moveTo if index == 0 else p.lineTo)(float(x), float(baseline + v * scale))
        pdf.drawPath(p)
    pdf.save()
    return buffer.getvalue(), np.asarray(expected)


def test_apple_vector_matches_known_voltages_and_preserves_missing_start():
    content, expected = vector_fixture()
    recording = detect_upload(content)
    assert recording.manufacturer == "Apple" and recording.device_bpm == 72
    assert recording.device_result == "Sinus Rhythm" and recording.duration == 30
    assert recording.rate == 512 and recording.start_seconds == 186 / 512
    np.testing.assert_allclose(recording.samples_mv, expected, atol=5e-6)
    assert not recording.can_analyze


def test_apple_missing_trace_falls_back_to_metadata():
    content = text_pdf("Apple Watch ECG", "Poor Recording - -- BPM Average",
                       "25 mm/s, 10 mm/mV, Lead I, 512 Hz")
    recording = detect_upload(content)
    assert recording.device_result == "Poor Recording"
    assert recording.samples_mv is None and recording.warnings


@pytest.mark.parametrize("title", ["Samsung Health Monitor ECG", "Fitbit Heart Rhythm Assessment"])
def test_other_device_pdfs_are_rejected(title):
    with pytest.raises(ValueError, match="supported Apple Watch"):
        detect_upload(text_pdf(title, "Sinus Rhythm"))


@pytest.mark.parametrize("value", [b"", b"%PDF-1.7 broken", b"bpm\n80\n81\n", b"x" * (16 * 1024 * 1024 + 1)])
def test_invalid_uploads_are_rejected(value):
    with pytest.raises(ValueError):
        detect_upload(value)


def test_generic_csv_common_contract():
    content = b"time_ms,voltage_uv\n0,100\n2,-300\n4,100\n"
    upload = detect_upload(content)
    recording = standardize_csv(upload, content, upload.rate, upload.unit)
    assert recording.can_analyze and recording.rate == 500 and recording.manufacturer is None
    np.testing.assert_allclose(recording.samples_mv, [.1, -.3, .1])


@pytest.mark.parametrize("label, expected", [
    ("N", "Normal Rhythm Pattern"), ("A", "Possible Atrial Fibrillation"),
    ("O", "Unspecified Rhythm Pattern"), ("~", "Unclassifiable Recording"),
])
def test_category_copies_are_detailed_and_cautious(label, expected):
    finding = interpret(label)
    assert set(FINDINGS) == set("NAO~")
    assert finding.title == expected
    education = " ".join(finding.education)
    assert len(education.split()) >= 40
    assert len(finding.characteristics.split()) >= 8
    full = " ".join([finding.title, finding.explanation, education, finding.meaning, finding.next_step]).lower()
    for unsafe in ("your heart is healthy", "you have atrial fibrillation", "medically cleared",
                   "you are disease-free", "premature ventricular", "atrial flutter"):
        assert unsafe not in full


@pytest.mark.parametrize("label", list("NAO~"))
def test_two_page_report_shares_template_and_emergency_copy(label):
    from pulseai.parsers.base import Recording
    raw = np.sin(np.arange(9000) / 50)
    record = Recording("CSV", "Demonstration", "mV", rate=300, duration=30, samples_mv=raw)
    finding = interpret(label)
    with pdfplumber.open(BytesIO(make_report(record, finding, "No heuristic warnings"))) as pdf:
        assert len(pdf.pages) == 2
        first, second = (page.extract_text() for page in pdf.pages)
        assert "Your ECG Result" in first and finding.title in first and "Page 1" in first
        assert "Understanding Your Result" in first and "local emergency number" in first
        assert "General Symptoms and Characteristics" in first and "Suggested Next Steps" in first
        assert "ECG Recording Details" in second and "Sources and Model Limitations" in second
        assert "Page 2" in second and "PhysioNet" in second
        for page in pdf.pages:
            assert all(44 <= char["x0"] < char["x1"] <= 568 and 12 < char["top"] < 775 for char in page.chars)


def test_pdf_contains_separate_results_guidance_preview_and_opt_in_date():
    content, _ = vector_fixture()
    pdf = detect_upload(content)
    report_args = (pdf, interpret(reason=pdf.inference_block), "Preview only")
    for include_date in (False, True):
        with pdfplumber.open(BytesIO(make_report(*report_args, include_date=include_date))) as report:
            text = "\n".join(p.extract_text() for p in report.pages)
            assert "Original Apple Watch result" in text and "Sinus Rhythm" in text
            assert "Independent analysis unavailable" in text and "local emergency number" in text
            assert "Apple Watch PDF waveform preview" in text
            assert ("Feb 1, 2024" in text) == include_date


def test_genuine_apple_pdf_upload_to_report(monkeypatch):
    env = "PULSEAI_REAL_APPLE_PDF"
    fixture = os.environ.get(env)
    if not fixture:
        pytest.skip(f"Set {env} to the public WatchLink fixture.")
    data = Path(fixture).read_bytes()
    monkeypatch.setattr(st, "file_uploader", lambda *_, **__: BytesIO(data))
    recording = detect_upload(data)
    assert recording.manufacturer == "Apple" and recording.device_result == "Poor Recording"
    assert recording.samples_mv is not None
    assert not recording.can_analyze
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception and not app.error
    assert any("Poor Recording" in item.value for item in app.markdown)
    assert not any(item.label == "Analyze ECG" for item in app.button)
    assert app.get("download_button")[0].proto.label == "Download ECG Report"


def test_genuine_apple_csv_upload_runs_cnn_and_offers_report(monkeypatch):
    path = os.environ.get("PULSEAI_REAL_APPLE_CSV")
    if not path:
        pytest.skip("Set PULSEAI_REAL_APPLE_CSV to a public Apple Health waveform export.")
    raw = Path(path).read_bytes()
    monkeypatch.setattr(st, "file_uploader", lambda *_, **__: BytesIO(raw))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception and not app.error
    assert app.button[0].label == "Analyze ECG"
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.get("download_button")[0].proto.label == "Download ECG Report"
    assert any("Sinus Rhythm" in item.value for item in app.markdown)


def test_unsupported_upload_never_shows_a_prediction(monkeypatch):
    monkeypatch.setattr(st, "file_uploader", lambda *_, **__: BytesIO(b"bpm\n70\n72\n"))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception and app.error
    assert "voltage" in app.error[0].value
    assert not app.button and not app.get("download_button")


def test_insufficient_signal_explanation_does_not_claim_a_model_prediction():
    finding = interpret("~", reason="The waveform could not be analyzed.")
    assert finding.title == "Independent analysis unavailable"
    assert finding.explanation == "The waveform could not be analyzed."


def test_uploaded_recording_change_and_reset_clear_previous_result(monkeypatch):
    uploads = [
        (ROOT / "samples/sample_normal.csv").read_bytes(),
        (ROOT / "samples/sample_afib.csv").read_bytes(),
    ]
    content = uploads[0]

    def upload(*args, key, **kwargs):
        return BytesIO(content) if key == "ecg_upload_0" else None

    monkeypatch.setattr(st, "file_uploader", upload)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.button[0].click().run()
    assert app.get("download_button")
    content = uploads[1]
    app.run()
    assert not app.get("download_button")
    app.button[0].click().run()
    assert app.get("download_button")
    next(button for button in app.button if button.label == "Upload New ECG").click().run()
    assert not app.exception
    assert app.session_state["input_generation"] == 1
    assert not app.get("plotly_chart") and not app.get("download_button")

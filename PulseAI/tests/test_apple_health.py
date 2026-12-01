import numpy as np
import pytest

from pulseai.apple_health import load_apple_ecg


def apple_export(samples, rate="512 hertz", unit="µV"):
    header = (
        '\ufeffName,Test Person\r\nRecorded Date,2024-01-01\r\n'
        'Classification,Sinus Rhythm\r\nDevice,"Watch6,14"\r\n'
        f'Sample Rate,{rate}\r\nLead,Lead I\r\nUnit,{unit}\r\n\r\n'
    )
    return (header + "\r\n".join(samples) + "\r\n").encode()


def test_apple_export_accepts_decimal_formats_and_converts_to_mv():
    samples = ["125.5", "-25,5", '"10,25"', "0"] * 256
    waveform, rate = load_apple_ecg(apple_export(samples))
    assert rate == 512
    np.testing.assert_allclose(waveform[:4], [0.1255, -0.0255, 0.01025, 0])


@pytest.mark.parametrize(
    ("samples", "rate", "unit", "error"),
    [
        (["1"] * 1024, "0", "µV", "sample rate"),
        (["1"] * 1024, "unknown", "µV", "Sample Rate"),
        (["1"] * 1024, "512", "unknown", "unit"),
        (["1", "", "2"], "512", "µV", "empty sample"),
        (["1", "NaN"], "512", "µV", "Invalid waveform"),
        (["1", "2"], "512", "µV", "2 seconds"),
    ],
)
def test_apple_export_rejects_malformed_waveform(samples, rate, unit, error):
    with pytest.raises(ValueError, match=error):
        load_apple_ecg(apple_export(samples, rate, unit))

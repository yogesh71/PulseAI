"""Versioned recording-level transformations shared by training and inference."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt


@dataclass(frozen=True)
class Preprocessing:
    rate: int = 300
    low_hz: float = 0.5
    high_hz: float = 40
    min_seconds: float = 8
    max_seconds: float = 60
    clip: float = 8
    version: int = 1

    def __post_init__(self):
        if (self.version != 1 or not isinstance(self.rate, int)
                or not 100 <= self.rate <= 2000
                or not 0 < self.low_hz < self.high_hz < min(self.rate, 100) / 2
                or not 2 <= self.min_seconds < self.max_seconds <= 120
                or not 0 < self.clip <= 100):
            raise ValueError("Unsupported rhythm preprocessing configuration.")


def preprocess(samples_mv, input_rate, config):
    """Validate, resample with anti-aliasing, and filter; return mV and model input."""
    samples = np.asarray(samples_mv, dtype=np.float64)
    if samples.ndim != 1 or not np.isfinite(input_rate) or not 100 <= input_rate <= 2000:
        raise ValueError("Provide one ECG lead sampled at 100–2,000 Hz.")
    duration = len(samples) / input_rate
    if not config.min_seconds <= duration <= 120:
        raise ValueError(f"Provide an ECG recording between {config.min_seconds:g} and 120 seconds.")
    if not np.all(np.isfinite(samples)):
        raise ValueError("The waveform contains missing or nonfinite samples. Re-export the recording.")
    if np.max(np.abs(samples)) > 100:
        raise ValueError("Waveform exceeds 100 mV. Check the declared voltage unit.")
    exact_ratio = Fraction(config.rate) / Fraction(str(input_rate))
    ratio = exact_ratio.limit_denominator(2000)
    if ratio != 1:
        samples = resample_poly(samples, ratio.numerator, ratio.denominator)
    if ratio != exact_ratio:
        # The bounded polyphase ratio controls filter size. Correct its clock
        # drift before labeling the output at the model's exact sampling rate.
        count = -(-len(samples_mv) * exact_ratio.numerator // exact_ratio.denominator)
        target = np.arange(count) * float(ratio / exact_ratio)
        samples = np.interp(target, np.arange(len(samples)), samples)
    band = butter(3, [config.low_hz, config.high_hz], btype="bandpass", fs=config.rate, output="sos")
    filtered = sosfiltfilt(band, samples)
    model_segment = filtered[:round(config.max_seconds * config.rate)]
    centered = model_segment - model_segment.mean()
    spread = centered.std()
    normalized = np.clip(centered / max(spread, 1e-8), -config.clip, config.clip)
    return filtered, normalized.astype(np.float32)

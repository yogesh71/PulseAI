"""Common recording contract. Only raw waveforms may reach the CNN."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

MAX_UPLOAD_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class Recording:
    source: str
    method: str
    scaling: str
    manufacturer: Optional[str] = None
    model: Optional[str] = None
    recorded_at: Optional[str] = None
    device_result: Optional[str] = None
    device_bpm: Optional[int] = None
    lead: Optional[str] = None
    duration: Optional[float] = None
    rate: Optional[float] = None
    samples_mv: Optional[np.ndarray] = None
    start_seconds: float = 0
    warnings: tuple = ()
    inference_block: Optional[str] = None

    def __post_init__(self):
        if self.rate is not None and (not np.isfinite(self.rate) or not 100 <= self.rate <= 2000):
            raise ValueError("The ECG sample rate must be between 100 and 2,000 Hz.")
        if self.samples_mv is not None:
            if (self.rate is None or self.samples_mv.ndim != 1 or len(self.samples_mv) < 2
                    or not np.isfinite(self.samples_mv).all() or np.max(abs(self.samples_mv)) > 100):
                raise ValueError("The ECG waveform, sample rate, or voltage scale is invalid.")
        if self.source == "PDF" and not self.inference_block:
            raise ValueError("PDF reconstructions are preview-only.")

    @property
    def can_analyze(self):
        return self.samples_mv is not None and not self.inference_block

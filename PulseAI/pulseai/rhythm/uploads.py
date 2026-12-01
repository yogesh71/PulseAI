"""Interpret standard waveform CSVs and compatible Apple Health ECG exports."""

from dataclasses import dataclass
import csv
import io
import re
from typing import Optional

import numpy as np
import pandas as pd

from pulseai.apple_health import UNIT_TO_MV, apple_delimiter, ecg_text, load_apple_ecg

VOLTAGE = {"ecg", "voltage", "amplitude", "signal", "sample", "samples", "lead i", "lead 1", "leadi"}
TIMES = {"time", "timestamp", "time s", "timestamp s", "seconds", "time sec",
         "time ms", "timestamp ms", "milliseconds"}
UNIT_LABELS = {"uv": "µV", "mv": "mV", "v": "V"}


@dataclass(frozen=True)
class Upload:
    samples: np.ndarray
    rate: Optional[float] = None
    unit: Optional[str] = None
    apple: bool = False
    timestamps_aligned: bool = False

    def millivolts(self, unit=None):
        return self.samples * UNIT_TO_MV[self.unit or unit]


def clean_header(text):
    text = text.casefold().replace("μ", "u")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def voltage_header(name):
    if name in UNIT_TO_MV:
        return name
    if name in VOLTAGE:
        return ""
    label, _, unit = name.rpartition(" ")
    return unit if label in VOLTAGE and unit in UNIT_TO_MV else None


def regularize_timestamps(values, milliseconds, samples):
    numbers = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    if np.isfinite(numbers).all():
        times = (numbers - numbers[0]) / (1000 if milliseconds else 1)
    elif milliseconds or np.isfinite(numbers).any():
        raise ValueError("Use consistent finite numeric timestamps or ISO date-times.")
    else:
        dates = pd.to_datetime(values, utc=True, errors="coerce", format="ISO8601")
        if dates.isna().any():
            raise ValueError("Use numeric timestamps or ISO date-times.")
        times = (dates - dates.iloc[0]).dt.total_seconds().to_numpy()
    differences = np.diff(times)
    median = float(np.median(differences))
    if median <= 0 or not np.isfinite(median) or np.any(abs(differences - median) > median * 0.05):
        raise ValueError("Timestamps must increase at a consistent interval without gaps.")
    rate = (len(times) - 1) / times[-1]
    if abs(rate - round(rate)) < 1e-6:
        rate = float(round(rate))
    if not 100 <= rate <= 2000:
        raise ValueError("Timestamps imply a rate outside 100–2,000 Hz. Check seconds versus milliseconds.")
    grid = np.linspace(0, times[-1], len(times))
    aligned = bool(np.max(np.abs(times - grid)) > 1e-8)
    if aligned:
        samples = np.interp(grid, times, samples)
    return samples, float(rate), aligned


def read_upload(content):
    if content.startswith((b"%PDF", b"PK\x03\x04")):
        raise ValueError("Select an individual waveform CSV from your device export.")
    try:
        text = ecg_text(content)
    except UnicodeDecodeError as exc:
        raise ValueError("Select an ECG waveform CSV encoded as UTF-8 or BOM-marked UTF-16.") from exc
    if apple_delimiter(text):
        samples, rate = load_apple_ecg(content)
        return Upload(samples, rate, "mv", apple=True)
    try:
        rows = csv.reader(io.StringIO(text), strict=True)
        first = next((row for row in rows if row), [])
    except csv.Error as exc:
        raise ValueError("The ECG CSV header contains malformed quoting.") from exc

    names = [clean_header(name) for name in first]
    candidates = [(i, voltage_header(name)) for i, name in enumerate(names)
                  if voltage_header(name) is not None]
    if len(candidates) != 1:
        raise ValueError("Provide exactly one ECG voltage column such as ecg, voltage_mv or Lead I (µV). BPM-only files have no ECG waveform.")
    index, unit = candidates[0]
    clocks = [i for i, name in enumerate(names) if name in TIMES]
    if len(clocks) > 1:
        raise ValueError("Provide at most one timestamp column.")
    try:
        frame = pd.read_csv(io.StringIO(text), header=None, skiprows=rows.line_num, skip_blank_lines=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The CSV contains no waveform samples.") from exc
    if frame.shape[1] != len(names) or len(frame) < 2:
        raise ValueError("Provide consistent CSV rows with at least two waveform samples.")
    samples = pd.to_numeric(frame.iloc[:, index], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(samples).all():
        raise ValueError("The ECG voltage column contains missing or nonnumeric samples.")
    rate, aligned = None, False
    if clocks:
        clock = clocks[0]
        samples, rate, aligned = regularize_timestamps(
            frame.iloc[:, clock], names[clock].endswith(" ms") or names[clock] == "milliseconds", samples,
        )
    return Upload(samples, rate, unit or None, timestamps_aligned=aligned)

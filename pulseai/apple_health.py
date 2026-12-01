"""Read the waveform from an individual Apple Health ECG export."""

import csv
import io
from itertools import islice
import re

import numpy as np

UNIT_TO_MV = {"uv": 0.001, "mv": 1.0, "v": 1000.0}
DECIMAL = r"[+-]?(?:[0-9]+(?:[.,][0-9]+)?|[.,][0-9]+)"


APPLE_KEYS = {"sample rate", "lead", "unit"}


def ecg_text(content):
    encoding = "utf-16" if content.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    return content.decode(encoding)


def apple_delimiter(text):
    """Identify the metadata delimiter without mistaking decimal commas for columns."""
    for delimiter in (",", ";", "\t"):
        rows = csv.reader(io.StringIO(text), delimiter=delimiter)
        keys = {row[0].strip().casefold() for row in islice(rows, 25) if len(row) >= 2}
        if "sample rate" in keys and len(keys & APPLE_KEYS) >= 2:
            return delimiter
    return None


def load_apple_ecg(content):
    """Return millivolt samples and the sampling rate from compatible exports."""
    metadata = {}
    samples = []
    missing_row = False
    try:
        text = ecg_text(content)
        delimiter = apple_delimiter(text) or ","
        rows = csv.reader(io.StringIO(text), delimiter=delimiter, strict=True)
        for row in rows:
            if not any(field.strip() for field in row):
                missing_row |= bool(samples)
                continue
            key = row[0].strip().casefold()
            # Comma-delimited exports sometimes leave decimal-comma numbers unquoted.
            value = ",".join(row).strip() if delimiter == "," else row[0].strip()
            numeric = (len(row) == 1 or delimiter == ",") and re.fullmatch(DECIMAL, value)
            if not samples and not numeric:
                if key in APPLE_KEYS:
                    if len(row) != 2 or key in metadata:
                        raise ValueError("The Apple ECG header has invalid or repeated metadata.")
                    metadata[key] = row[1].strip()
                elif APPLE_KEYS <= metadata.keys() and not (
                    len(row) == 1 and re.fullmatch(r"lead i(?:\s*\([^)]*\))?", key)
                ):
                    raise ValueError(f"Invalid waveform sample at Apple ECG CSV line {rows.line_num}.")
                continue
            if missing_row:
                raise ValueError("The Apple ECG waveform contains an empty sample row.")
            if not numeric:
                raise ValueError(f"Invalid waveform sample at Apple ECG CSV line {rows.line_num}.")
            if not APPLE_KEYS <= metadata.keys():
                raise ValueError("The Apple ECG CSV must provide Sample Rate, Lead, and Unit before the waveform.")
            samples.append(float(value.replace(",", ".")))
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError("Choose an individual Apple Health ECG CSV from the electrocardiograms folder.") from exc

    rate_match = re.fullmatch(
        rf"({DECIMAL})(?:\s*(?:hz|hertz))?",
        metadata.get("sample rate", ""), flags=re.IGNORECASE,
    )
    if rate_match is None:
        raise ValueError("The Apple ECG CSV must contain a valid Sample Rate header.")
    rate = float(rate_match[1].replace(",", "."))
    if not 100 <= rate <= 2000:
        raise ValueError("The Apple ECG sample rate must be between 100 and 2,000 Hz.")
    if metadata.get("lead", "").casefold() not in {"lead i", "i"}:
        raise ValueError("The Apple ECG CSV must identify its waveform as Lead I.")
    unit = metadata.get("unit", "").casefold().replace("μ", "u")
    if unit not in UNIT_TO_MV:
        raise ValueError("The Apple ECG unit must be µV, mV, or V.")
    waveform = np.asarray(samples, dtype=np.float64) * UNIT_TO_MV[unit]
    if not np.isfinite(waveform).all():
        raise ValueError("The Apple ECG waveform must contain finite samples.")
    if not 2 * rate <= len(waveform) <= 1800 * rate:
        raise ValueError("The Apple ECG waveform must contain between 2 seconds and 30 minutes of samples.")
    return waveform, rate

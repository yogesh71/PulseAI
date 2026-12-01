"""Apple PDF vector preview and metadata, independent of waveform CSV inference."""

from collections import Counter
import re

import numpy as np

from pulseai.apple_health import apple_delimiter, ecg_text
from .base import Recording
from .pdf import RESULT, reading_date, reported_bpm, reported_rate, result_label

POINTS_PER_MM = 72 / 25.4
PDF_LIMIT = (
    "PulseAI can display information from this Apple Watch ECG PDF, but independent AI "
    "analysis requires a compatible raw ECG CSV recording."
)


def matches_pdf(text):
    return bool(re.search(r"watchOS\b|\bApple Watch\b", text, re.I)
                and re.search(r"\bECG\b|Electrocardiogram", text, re.I))


def vector_trace(page, rate, speed, gain):
    """Recover plotted points only when the grid, pulse and sample clock agree."""
    lines = page.lines
    curves = page.curves
    if len(lines) > 10000 or len(curves) > 2000 or sum(len(c.get("pts", ())) for c in curves) > 100000:
        raise ValueError("The vector drawing exceeds the supported complexity.")
    bands = Counter((round(line["top"], 2), round(line["bottom"], 2))
                    for line in lines if line["width"] < .02 and 55 < line["height"] < 120)
    bands = sorted(band for band, count in bands.items() if count >= 100)
    if len(bands) != 3 or any(a[1] >= b[0] for a, b in zip(bands, bands[1:])):
        raise ValueError("The three ECG graph strips could not be verified.")
    centers = [(top + bottom) / 2 for top, bottom in bands]
    scale = gain * POINTS_PER_MM
    step = speed * POINTS_PER_MM / rate
    pulses = []
    strips = [[], [], []]
    for curve in curves:
        color = curve.get("stroking_color")
        points = np.asarray(curve["pts"], dtype=float)
        if not curve.get("stroke") or curve.get("fill") or not len(points):
            continue
        red = isinstance(color, (tuple, list)) and len(color) == 3 and color[0] >= .65 and max(color[1:]) <= .28
        linear = [item[0] for item in curve["path"]] == ["m"] + ["l"] * (len(points) - 1)
        if red and linear and len(points) >= 2:
            for i, (top, bottom) in enumerate(bands):
                if np.all((points[:, 1] >= top - 8) & (points[:, 1] <= bottom + 8)):
                    strips[i].append(points)
                    break
        if linear and len(points) == 6 and not red:
            x, y = points.T
            if (bands[0][0] <= y.min() < y.max() <= bands[0][1] and np.all(np.diff(x) >= 0)
                    and np.allclose(y[[0, 1, 4, 5]], y[0], atol=.02)
                    and abs(y[2] - y[3]) < .02 and abs((y[0] - y[2]) / scale - 1) < .03
                    and abs(x[1] - x[2]) < .02 and abs(x[3] - x[4]) < .02):
                pulses.append((x[0], x[-1], y[0]))
    if len(pulses) != 1:
        raise ValueError("The printed one-millivolt calibration pulse could not be verified.")
    origin, pulse_end, baseline = pulses[0]
    all_samples, offset = [], 0
    strip_length = round(rate * 10)
    for i, chunks in enumerate(strips):
        if not chunks:
            raise ValueError("An ECG strip is missing or is only available as an image.")
        chunks.sort(key=lambda item: item[0, 0])
        merged = [chunks[0]]
        for previous, current in zip(chunks, chunks[1:]):
            if not np.allclose(previous[-1], current[0], rtol=0, atol=.012):
                raise ValueError("The ECG vector contains a break or overlap.")
            merged.append(current[1:])
        points = np.concatenate(merged)
        x, y = points.T
        start = round((x[0] - origin) / step)
        expected = origin + np.arange(start, start + len(x)) * step
        if (start < 0 or start + len(x) != strip_length or (i and start != 0)
                or (i == 0 and (start > rate / 2 or x[0] < pulse_end - .02))
                or not np.all(np.isfinite(points)) or not np.allclose(x, expected, rtol=0, atol=.025)):
            raise ValueError("The ECG paths do not follow the printed sampling clock.")
        if i == 0:
            offset = start / rate
        volts = (baseline + centers[i] - centers[0] - y) / scale
        if all_samples and abs(volts[0] - all_samples[-1][-1]) > .75:
            raise ValueError("The ECG voltage is discontinuous at a strip boundary.")
        all_samples.append(volts)
    return np.concatenate(all_samples), offset


def parse_pdf(page, text):
    line = next((line for line in text.splitlines()
                 if re.match(rf"^\s*(?:{RESULT})\s*(?:[—–-]|$)", line, re.I)), "")
    classification = re.match(rf"\s*({RESULT})", line, re.I)
    model = re.search(r"\b(Watch\d{1,2},\d{1,2})\b", text)
    calibration = re.search(r"(\d+(?:\.\d+)?)\s*mm/s\s*,\s*(\d+(?:\.\d+)?)\s*mm/mV", text, re.I)
    rate = reported_rate(text)
    wave, offset = None, 0
    warnings = []
    if page.rotation or not calibration or not rate:
        warnings.append("The PDF orientation or printed sampling and voltage scales could not be verified.")
    else:
        speed, gain = map(float, calibration.groups())
        if speed != 25 or gain != 10:
            warnings.append("The printed ECG scale is outside the verified preview layout.")
        else:
            try:
                wave, offset = vector_trace(page, rate, speed, gain)
                if offset:
                    warnings.append(f"The printed trace starts at {offset:.2f} s. Missing leading samples were not filled.")
            except ValueError as exc:
                warnings.append(str(exc))
    return Recording(
        "PDF", "Calibrated vector preview" if wave is not None else "Device metadata",
        "Printed 25 mm/s and 10 mm/mV with verified calibration pulse" if wave is not None else "Unavailable",
        manufacturer="Apple", model=model[1] if model else None,
        recorded_at=reading_date(text), device_result=classification[1] if classification else None,
        device_bpm=reported_bpm(line), lead="I" if re.search(r"\bLead I\b", text) else None,
        duration=30.0 if wave is not None else None, rate=rate, samples_mv=wave,
        start_seconds=offset, warnings=tuple(warnings), inference_block=PDF_LIMIT,
    )


def csv_metadata(content):
    import csv
    import io
    from itertools import islice

    text = ecg_text(content)
    delimiter = apple_delimiter(text)
    fields = {}
    for row in islice(csv.reader(io.StringIO(text), delimiter=delimiter), 25):
        if len(row) == 2:
            key = row[0].strip().casefold()
            if key in {"device", "classification", "recorded date", "unit"}:
                fields[key] = row[1].strip()
    model = re.fullmatch(r"Watch\d{1,2},\d{1,2}", fields.get("device", ""))
    return dict(manufacturer="Apple", model=model[0] if model else None, lead="I",
                device_result=result_label(fields.get("classification", "")),
                recorded_at=reading_date("Recorded Date," + fields.get("recorded date", "")),
                scaling=f"Apple Health {fields.get('unit', 'voltage')} converted to mV")

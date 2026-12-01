"""Inspect a recording and classify its rhythm using a trained checkpoint."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from wfdb.processing import xqrs_detect

from .model import LABELS, MODEL_VERSION, RhythmCNN, recording_batch
from .preprocess import Preprocessing, preprocess

@dataclass(frozen=True)
class Inspection:
    filtered: np.ndarray
    model_input: np.ndarray
    rate: int
    quality: str
    warnings: tuple
    heart_rate: Optional[float]


def load_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("version") != MODEL_VERSION or tuple(state.get("labels", ())) != LABELS:
        raise ValueError("This checkpoint is incompatible with PulseAI rhythm analysis.")
    config = Preprocessing(**state["preprocessing"])
    model = RhythmCNN()
    model.load_state_dict(state["weights"])
    if any(not torch.isfinite(item).all() for item in model.state_dict().values()):
        raise ValueError("The rhythm checkpoint contains nonfinite parameters.")
    return model.eval(), config


def inspect_recording(raw, rate, config):
    filtered, model_input = preprocess(raw, rate, config)
    segment = filtered[:len(model_input)]
    raw_segment = np.asarray(raw)[:round(config.max_seconds * rate)]
    warnings = []
    # Take a robust range so a lone transient does not rescue a flat recording.
    low, high = np.percentile(segment, [1, 99])
    if high - low < 0.015:
        warnings.append("The segment used for analysis has very little sustained waveform variation.")
        return Inspection(filtered, model_input, config.rate, "Insufficient signal", tuple(warnings), None)
    if float(np.mean(np.diff(raw_segment) == 0)) > 0.35:
        warnings.append("Many consecutive samples are identical. Check for clipping, dropouts, or coarse quantization.")
    if np.std(segment) < 0.35 * np.std(raw_segment):
        warnings.append("Much of the signal variation is outside the ECG passband.")
    heart_rate = None
    if not warnings:
        try:
            peaks = xqrs_detect(segment, config.rate, verbose=False)
        except (RuntimeError, ValueError, IndexError, FloatingPointError, ZeroDivisionError):
            peaks = np.empty(0)
        intervals = np.diff(peaks) / config.rate
        if len(intervals) >= 5:
            median = np.median(intervals)
            plausible = np.all((intervals >= 0.30) & (intervals <= 2))
            coverage = (peaks[-1] - peaks[0]) / len(segment)
            radius = round(0.04 * config.rate)
            magnitude = np.abs(segment - np.median(segment))
            local_maxima = [magnitude[max(0, i - radius):i + radius + 1].max() for i in peaks]
            distinct_peaks = np.median(local_maxima) >= 1.15 * np.quantile(magnitude, 0.90)
            if plausible and distinct_peaks and coverage >= 0.70 and np.median(abs(intervals - median)) <= 0.15 * median:
                heart_rate = float(60 / median)
    if heart_rate is None:
        warnings.append("A heart-rate estimate was withheld because peak detection or interval consistency was insufficient.")
    quality = "Review warnings" if len(warnings) else "No heuristic warnings"
    return Inspection(filtered, model_input, config.rate, quality, tuple(warnings), heart_rate)


@torch.inference_mode()
def classify(model, inspection):
    if inspection.quality == "Insufficient signal":
        raise ValueError("There is too little signal variation for rhythm classification.")
    x, lengths = recording_batch([torch.from_numpy(inspection.model_input)])
    logits = model(x, lengths)
    if logits.shape != (1, len(LABELS)) or not torch.isfinite(logits).all():
        raise ValueError("The model did not produce valid rhythm scores.")
    values = logits.softmax(dim=-1)[0].tolist()
    scores = dict(zip(LABELS, values))
    return max(scores, key=scores.get), scores

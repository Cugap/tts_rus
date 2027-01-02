"""Pure NumPy audio DSP helpers shared by the engine pipeline and scripts.

This module is intentionally free of ``app.config`` imports so it stays
lightweight and can be used from standalone scripts such as
``scripts/prepare_speaker.py``. All helpers operate on float audio in the
``[-1, 1]`` range.
"""
from __future__ import annotations

import numpy as np

DEFAULT_TRIM_THRESHOLD_DB = -40.0
DEFAULT_TARGET_PEAK_DB = -1.0
DEFAULT_TRIM_SAFETY_S = 0.1


def trim_silence(
    data: np.ndarray,
    sr: int,
    threshold_db: float = DEFAULT_TRIM_THRESHOLD_DB,
    min_duration: float = DEFAULT_TRIM_SAFETY_S,
) -> np.ndarray:
    """Trim leading and trailing silence.

    *threshold_db* is the silence threshold; *min_duration* is the safety
    margin (seconds) kept on each side of the detected speech.
    """
    threshold = 10.0 ** (threshold_db / 20.0)
    mask = np.abs(data) > threshold
    if not mask.any():
        return data
    safety = int(sr * min_duration)
    start = max(0, int(np.argmax(mask)) - safety)
    end = min(len(data), len(data) - int(np.argmax(mask[::-1])) + safety)
    return data[start:end]


def normalize_peak(
    data: np.ndarray, target_db: float = DEFAULT_TARGET_PEAK_DB
) -> np.ndarray:
    """Normalize peak amplitude to *target_db* dBFS."""
    if len(data) == 0:
        return data
    peak = np.max(np.abs(data))
    if peak <= 0:
        return data
    target_amp = 10.0 ** (target_db / 20.0)
    gain = target_amp / peak
    return np.clip(data * gain, -1.0, 1.0)


def trim_to_duration(data: np.ndarray, sr: int, max_seconds: float) -> np.ndarray:
    """Trim/crop audio to at most *max_seconds* (from the middle)."""
    max_samples = int(max_seconds * sr)
    if len(data) <= max_samples:
        return data
    # Take from the middle — usually the most stable part
    start = (len(data) - max_samples) // 2
    return data[start : start + max_samples]

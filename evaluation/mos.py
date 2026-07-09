"""Objective proxy utilities for TTS evaluation."""

from __future__ import annotations

import numpy as np


def signal_quality_proxy(audio: np.ndarray) -> float:
    """Return a deterministic 1-5 quality proxy based on clipping and energy."""
    if audio.size == 0:
        return 1.0
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(np.square(audio))))
    clipping_penalty = 1.0 if peak >= 0.999 else 0.0
    energy_score = min(1.0, rms / 0.08)
    return float(np.clip(1.0 + 4.0 * energy_score - clipping_penalty, 1.0, 5.0))


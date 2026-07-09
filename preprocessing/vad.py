"""Energy-based voice activity detection."""

from __future__ import annotations

import numpy as np


def speech_ratio(audio: np.ndarray, sample_rate: int = 16000, frame_ms: int = 30, threshold: float = 0.005) -> float:
    """Return the fraction of frames containing speech-like energy."""
    if audio.size == 0:
        return 0.0
    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    usable = audio[: len(audio) - (len(audio) % frame_len)]
    if usable.size == 0:
        usable = audio
    frames = usable.reshape(-1, frame_len) if usable.size >= frame_len else usable.reshape(1, -1)
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    return float(np.mean(rms >= threshold))


def has_voice(audio: np.ndarray, sample_rate: int = 16000, threshold: float = 0.005) -> bool:
    """Return true when at least ten percent of frames have speech-like energy."""
    return speech_ratio(audio, sample_rate=sample_rate, threshold=threshold) >= 0.1


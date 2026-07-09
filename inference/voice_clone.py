"""Voice cloning wrapper."""

from __future__ import annotations

from pathlib import Path

from studyai_speech.inference.tts import synthesize


def clone_voice(text: str, speaker_wav: str | Path, output: str | Path, language: str = "en") -> Path:
    """Clone a voice by conditioning XTTS-v2 on a reference speaker waveform."""
    return synthesize(text=text, output=output, speaker_wav=speaker_wav, language=language)


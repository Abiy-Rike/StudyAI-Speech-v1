"""Audio loading, validation, and conversion utilities."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


@dataclass(frozen=True)
class AudioStats:
    """Audio metadata and quality flags."""

    path: str
    sample_rate: int
    duration_seconds: float
    channels: int
    peak: float
    rms: float
    clipped: bool
    empty: bool
    corrupt: bool
    sha256: str | None


def load_audio(path: str | Path, sample_rate: int = 16000) -> tuple[np.ndarray, int]:
    """Load an audio file as mono float32 at the target sample rate."""
    audio, sr = librosa.load(path, sr=sample_rate, mono=True)
    return np.asarray(audio, dtype=np.float32), int(sr)


def audio_hash(audio: np.ndarray) -> str:
    """Create a stable hash from quantized audio samples."""
    pcm = np.clip(audio, -1.0, 1.0)
    pcm16 = (pcm * np.iinfo(np.int16).max).astype(np.int16)
    return hashlib.sha256(pcm16.tobytes()).hexdigest()


def inspect_audio(path: str | Path, sample_rate: int = 16000) -> AudioStats:
    """Inspect an audio file and return quality metadata."""
    source = Path(path)
    try:
        info = sf.info(source)
        audio, sr = load_audio(source, sample_rate=sample_rate)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
        duration = float(len(audio) / sr) if sr else 0.0
        return AudioStats(
            path=str(source),
            sample_rate=int(info.samplerate),
            duration_seconds=duration,
            channels=int(info.channels),
            peak=peak,
            rms=rms,
            clipped=peak >= 0.999,
            empty=audio.size == 0 or duration <= 0,
            corrupt=False,
            sha256=audio_hash(audio) if audio.size else None,
        )
    except Exception:
        return AudioStats(str(source), 0, 0.0, 0, 0.0, 0.0, False, True, True, None)


def normalize_peak(audio: np.ndarray, peak_dbfs: float = -1.0) -> np.ndarray:
    """Peak-normalize audio to the requested dBFS ceiling."""
    if audio.size == 0:
        return audio
    peak = np.max(np.abs(audio))
    if peak <= 0:
        return audio
    target = 10 ** (peak_dbfs / 20.0)
    return np.clip(audio * (target / peak), -1.0, 1.0).astype(np.float32)


def trim_silence(audio: np.ndarray, sample_rate: int = 16000, top_db: int = 35) -> np.ndarray:
    """Trim leading and trailing silence."""
    if audio.size == 0:
        return audio
    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    return np.asarray(trimmed, dtype=np.float32)


def convert_audio(
    source: str | Path,
    target: str | Path,
    sample_rate: int = 16000,
    peak_dbfs: float = -1.0,
    trim_top_db: int = 35,
) -> AudioStats:
    """Convert audio to mono 16-bit PCM WAV at the target sample rate."""
    audio, sr = load_audio(source, sample_rate=sample_rate)
    audio = trim_silence(audio, sr, trim_top_db)
    audio = normalize_peak(audio, peak_dbfs)
    destination = Path(target)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(destination, audio, sample_rate, subtype="PCM_16")
    return inspect_audio(destination, sample_rate=sample_rate)


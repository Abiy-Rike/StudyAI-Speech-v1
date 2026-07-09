"""Metadata enrichment utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from studyai_speech.preprocessing.audio import inspect_audio


def enrich_audio_metadata(
    frame: pd.DataFrame,
    audio_column: str = "audio_path",
    sample_rate: int = 16000,
) -> pd.DataFrame:
    """Add duration, sample-rate, clipping, corruption, and audio hash columns."""
    rows = []
    for record in frame.to_dict("records"):
        stats = inspect_audio(Path(record[audio_column]), sample_rate=sample_rate)
        record.update(
            {
                "duration_seconds": stats.duration_seconds,
                "source_sample_rate": stats.sample_rate,
                "channels": stats.channels,
                "peak": stats.peak,
                "rms": stats.rms,
                "clipped": stats.clipped,
                "empty_audio": stats.empty,
                "corrupt_audio": stats.corrupt,
                "audio_sha256": stats.sha256,
            }
        )
        rows.append(record)
    return pd.DataFrame(rows)


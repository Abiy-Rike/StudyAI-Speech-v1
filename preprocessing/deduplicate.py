"""Deduplication helpers."""

from __future__ import annotations

import pandas as pd


def drop_duplicate_transcripts(frame: pd.DataFrame, text_column: str = "transcript") -> pd.DataFrame:
    """Drop duplicate transcripts using case-folded text."""
    work = frame.copy()
    work["_text_key"] = work[text_column].astype(str).str.casefold().str.strip()
    return work.drop_duplicates("_text_key").drop(columns=["_text_key"]).reset_index(drop=True)


def drop_duplicate_audio(frame: pd.DataFrame, hash_column: str = "audio_sha256") -> pd.DataFrame:
    """Drop duplicate audio rows when a hash column is available."""
    if hash_column not in frame.columns:
        return frame.reset_index(drop=True)
    return frame.drop_duplicates(hash_column, keep="first").reset_index(drop=True)


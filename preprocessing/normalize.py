"""Manifest normalization pipeline."""

from __future__ import annotations

import pandas as pd

from studyai_speech.preprocessing.text import normalize_text


def normalize_manifest(frame: pd.DataFrame, text_column: str = "transcript") -> pd.DataFrame:
    """Normalize transcripts and drop rows with empty normalized text."""
    normalized = frame.copy()
    normalized[text_column] = normalized[text_column].map(normalize_text)
    normalized = normalized[normalized[text_column].str.len() > 0].reset_index(drop=True)
    return normalized


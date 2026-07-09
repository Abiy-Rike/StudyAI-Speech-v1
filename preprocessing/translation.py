"""Speech translation manifest helpers."""

from __future__ import annotations

import pandas as pd


def build_bilingual_manifest(
    frame: pd.DataFrame,
    source_text_column: str = "transcript",
    target_text_column: str = "translation",
) -> pd.DataFrame:
    """Return rows that contain both source and target text."""
    required = [source_text_column, target_text_column]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise KeyError(f"Missing bilingual columns: {missing}")
    result = frame.copy()
    result = result[result[source_text_column].astype(str).str.len() > 0]
    result = result[result[target_text_column].astype(str).str.len() > 0]
    return result.reset_index(drop=True)


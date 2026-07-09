"""Character error rate."""

from __future__ import annotations

from jiwer import cer as jiwer_cer


def character_error_rate(references: list[str], predictions: list[str]) -> float:
    """Compute CER for reference and predicted transcripts."""
    return float(jiwer_cer(references, predictions))


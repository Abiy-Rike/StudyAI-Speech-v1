"""Word error rate."""

from __future__ import annotations

from jiwer import wer as jiwer_wer


def word_error_rate(references: list[str], predictions: list[str]) -> float:
    """Compute WER for reference and predicted transcripts."""
    return float(jiwer_wer(references, predictions))


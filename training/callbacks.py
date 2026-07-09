"""Training callbacks."""

from __future__ import annotations

from transformers import EarlyStoppingCallback


def build_callbacks(early_stopping_patience: int | None = None) -> list[object]:
    """Build callbacks for Hugging Face Trainer."""
    callbacks: list[object] = []
    if early_stopping_patience and early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=early_stopping_patience))
    return callbacks


"""Scheduler helpers."""

from __future__ import annotations


def resolve_training_steps(dataset_size: int, batch_size: int, grad_accum: int, epochs: int) -> int:
    """Compute optimizer steps from dataset size and gradient accumulation."""
    effective = max(1, batch_size * grad_accum)
    return max(1, (dataset_size * epochs) // effective)


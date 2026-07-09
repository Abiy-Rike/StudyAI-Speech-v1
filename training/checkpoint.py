"""Checkpoint path helpers."""

from __future__ import annotations

from pathlib import Path

from studyai_speech.utils.io import kaggle_aware_path


def default_checkpoint_dir(model_family: str) -> Path:
    """Return a Kaggle-aware checkpoint directory."""
    return kaggle_aware_path(
        Path("outputs") / "checkpoints" / model_family,
        Path("/kaggle/working/checkpoints") / model_family,
    )


def latest_checkpoint(directory: str | Path) -> Path | None:
    """Return the newest checkpoint directory, if one exists."""
    root = Path(directory)
    if not root.exists():
        return None
    checkpoints = [path for path in root.glob("checkpoint-*") if path.is_dir()]
    if not checkpoints:
        return None
    return max(checkpoints, key=lambda path: path.stat().st_mtime)


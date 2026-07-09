"""Input/output and configuration helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def is_kaggle() -> bool:
    """Return true when running inside a Kaggle notebook or kernel."""
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or Path("/kaggle").exists()


def kaggle_aware_path(default: str | Path, kaggle_path: str | Path) -> Path:
    """Select a Kaggle path when running on Kaggle, otherwise use the default."""
    return Path(kaggle_path if is_kaggle() else default)


def read_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file into a dictionary."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def write_json(data: Any, path: str | Path) -> None:
    """Write JSON with UTF-8 and stable indentation."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def read_manifest(path: str | Path) -> pd.DataFrame:
    """Read CSV, TSV, JSON, or JSONL manifests."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(source)
    if suffix == ".tsv":
        return pd.read_csv(source, sep="\t")
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(source, lines=True)
    if suffix == ".json":
        return pd.read_json(source)
    raise ValueError(f"Unsupported manifest format: {source}")


def write_manifest(df: pd.DataFrame, path: str | Path) -> None:
    """Write a manifest using extension-aware serialization."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix.lower()
    if suffix == ".csv":
        df.to_csv(target, index=False)
        return
    if suffix == ".tsv":
        df.to_csv(target, sep="\t", index=False)
        return
    if suffix in {".jsonl", ".ndjson"}:
        df.to_json(target, orient="records", lines=True, force_ascii=False)
        return
    if suffix == ".json":
        df.to_json(target, orient="records", indent=2, force_ascii=False)
        return
    raise ValueError(f"Unsupported manifest format: {target}")


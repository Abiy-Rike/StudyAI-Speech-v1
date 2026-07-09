"""Dataset merging and split generation."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from studyai_speech.datasets import get_loader
from studyai_speech.preprocessing.deduplicate import drop_duplicate_audio, drop_duplicate_transcripts
from studyai_speech.preprocessing.metadata import enrich_audio_metadata
from studyai_speech.preprocessing.normalize import normalize_manifest
from studyai_speech.preprocessing.translation import build_bilingual_manifest
from studyai_speech.utils.io import read_yaml
from studyai_speech.utils.logging import get_logger

LOGGER = get_logger(__name__)


def load_configured_datasets(config: dict[str, object]) -> pd.DataFrame:
    """Load all datasets declared in a dataset config."""
    frames: list[pd.DataFrame] = []
    for dataset_config in config.get("datasets", []):
        item = dict(dataset_config)
        loader_cls = get_loader(str(item["type"]))
        loader = loader_cls(
            path=str(item["path"]),
            language=str(item.get("language", "")),
            name=str(item.get("name", item["type"])),
            split=item.get("split"),
        )
        frames.append(loader.to_frame())
        LOGGER.info("Loaded %s records from %s", len(frames[-1]), item.get("name", item["type"]))
    if not frames:
        raise ValueError("No datasets were configured.")
    return pd.concat(frames, ignore_index=True)


def merge_and_split(config_path: str | Path, output_dir: str | Path) -> dict[str, Path]:
    """Merge configured datasets and create train, validation, test, and bilingual manifests."""
    config = read_yaml(config_path)
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    frame = load_configured_datasets(config)
    frame = normalize_manifest(frame)
    frame = enrich_audio_metadata(frame)
    dedup_config = config.get("deduplication", {}) or {}
    if dedup_config.get("transcript", True):
        frame = drop_duplicate_transcripts(frame)
    if dedup_config.get("audio", True):
        frame = drop_duplicate_audio(frame)
    usable = frame[(~frame["corrupt_audio"]) & (~frame["empty_audio"]) & (frame["transcript"].str.len() > 0)]
    split_config = config.get("splits", {}) or {}
    test_ratio = float(split_config.get("test", 0.05))
    validation_ratio = float(split_config.get("validation", 0.05))
    train_validation, test = train_test_split(usable, test_size=test_ratio, random_state=42, shuffle=True)
    adjusted_validation = validation_ratio / max(1e-9, 1.0 - test_ratio)
    train, validation = train_test_split(
        train_validation,
        test_size=adjusted_validation,
        random_state=42,
        shuffle=True,
    )
    paths = {
        "metadata": target / "metadata.csv",
        "train": target / "train.csv",
        "validation": target / "validation.csv",
        "test": target / "test.csv",
        "bilingual": target / "bilingual.csv",
    }
    frame.to_csv(paths["metadata"], index=False)
    train.to_csv(paths["train"], index=False)
    validation.to_csv(paths["validation"], index=False)
    test.to_csv(paths["test"], index=False)
    if "translation" in frame.columns:
        build_bilingual_manifest(frame).to_csv(paths["bilingual"], index=False)
    else:
        pd.DataFrame(columns=frame.columns).to_csv(paths["bilingual"], index=False)
    return paths


def main() -> None:
    """CLI entrypoint for dataset merging."""
    parser = argparse.ArgumentParser(description="Merge StudyAI-Speech datasets.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    paths = merge_and_split(args.config, args.output_dir)
    for name, path in paths.items():
        LOGGER.info("Wrote %s manifest to %s", name, path)


if __name__ == "__main__":
    main()


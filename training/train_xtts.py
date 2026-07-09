"""XTTS-v2 training and dataset preparation entrypoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from studyai_speech.training.checkpoint import default_checkpoint_dir, latest_checkpoint
from studyai_speech.utils.gpu import detect_device_profile
from studyai_speech.utils.io import read_yaml
from studyai_speech.utils.logging import get_logger

LOGGER = get_logger(__name__)


def prepare_xtts_manifest(
    manifest_path: str | Path,
    output_path: str | Path,
    audio_column: str = "audio_path",
    text_column: str = "transcript",
    speaker_column: str = "speaker_id",
) -> Path:
    """Write a Coqui-compatible pipe-separated XTTS metadata file."""
    frame = pd.read_csv(manifest_path)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if speaker_column not in frame.columns:
        frame[speaker_column] = "speaker_0"
    xtts = frame[[audio_column, text_column, speaker_column]].copy()
    xtts.to_csv(target, sep="|", header=False, index=False)
    return target


def train(config_path: str | Path) -> None:
    """Train XTTS-v2 when Coqui TTS training APIs are installed."""
    config = read_yaml(config_path)
    profile = detect_device_profile()
    training_config = config["training"]
    data_config = config["data"]
    output_dir = Path(training_config.get("output_dir") or default_checkpoint_dir("xtts"))
    output_dir.mkdir(parents=True, exist_ok=True)
    train_metadata = prepare_xtts_manifest(
        data_config["train_manifest"],
        output_dir / "train_metadata.csv",
        audio_column=data_config.get("audio_column", "audio_path"),
        text_column=data_config.get("text_column", "transcript"),
        speaker_column=data_config.get("speaker_column", "speaker_id"),
    )
    validation_metadata = prepare_xtts_manifest(
        data_config["validation_manifest"],
        output_dir / "validation_metadata.csv",
        audio_column=data_config.get("audio_column", "audio_path"),
        text_column=data_config.get("text_column", "transcript"),
        speaker_column=data_config.get("speaker_column", "speaker_id"),
    )
    try:
        from TTS.bin.train_tts import main as coqui_train
    except Exception as exc:
        raise RuntimeError(
            "XTTS training requires the optional Coqui TTS dependency. "
            "Install with: python -m pip install -e '.[tts]'"
        ) from exc
    LOGGER.info("Prepared XTTS metadata: %s and %s", train_metadata, validation_metadata)
    LOGGER.info("Detected %s (%s); launching Coqui trainer with output %s", profile.device, profile.gpu_name, output_dir)
    resume = latest_checkpoint(output_dir) if training_config.get("resume_from_checkpoint", "auto") == "auto" else None
    cli_args = [
        "--continue_path",
        str(resume) if resume else "",
        "--restore_path",
        str(resume) if resume else "",
    ]
    cli_args = [arg for arg in cli_args if arg]
    coqui_train(cli_args)


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Prepare and train XTTS-v2 for StudyAI-Speech.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()


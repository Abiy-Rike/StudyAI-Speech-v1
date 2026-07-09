"""Custom and Leyu manifest dataset loaders."""

from __future__ import annotations

from pathlib import Path

from studyai_speech.datasets.base_dataset import DatasetRecord, SpeechDatasetLoader
from studyai_speech.utils.io import read_manifest


class CustomDatasetLoader(SpeechDatasetLoader):
    """Load a user-provided manifest with flexible column names."""

    dataset_type = "custom"

    def load(self) -> list[DatasetRecord]:
        """Load records from CSV, TSV, JSON, or JSONL manifests."""
        frame = read_manifest(self.path)
        audio_col = _first_existing(frame.columns, ["audio_path", "audio", "path", "file", "wav"])
        text_col = _first_existing(frame.columns, ["transcript", "sentence", "text", "normalized_text"])
        language_col = "language" if "language" in frame.columns else None
        speaker_col = _optional_existing(frame.columns, ["speaker_id", "speaker", "client_id"])
        base_dir = self.path.parent
        records: list[DatasetRecord] = []
        for row in frame.itertuples(index=False):
            audio = Path(str(getattr(row, audio_col)))
            if not audio.is_absolute():
                audio = base_dir / audio
            records.append(
                DatasetRecord(
                    audio_path=str(audio.resolve()),
                    transcript=str(getattr(row, text_col)),
                    language=str(getattr(row, language_col)) if language_col else self.language,
                    speaker_id=str(getattr(row, speaker_col)) if speaker_col else None,
                    dataset=self.name,
                    split=self.split,
                )
            )
        return records


class LeyuDatasetLoader(CustomDatasetLoader):
    """Load Leyu manifests using the same normalized custom schema."""

    dataset_type = "leyu"


def _first_existing(columns: list[str] | object, candidates: list[str]) -> str:
    column_set = set(columns)
    for candidate in candidates:
        if candidate in column_set:
            return candidate
    raise KeyError(f"None of the required columns were found: {candidates}")


def _optional_existing(columns: list[str] | object, candidates: list[str]) -> str | None:
    column_set = set(columns)
    for candidate in candidates:
        if candidate in column_set:
            return candidate
    return None


"""Bible-style aligned speech dataset loader."""

from __future__ import annotations

from pathlib import Path

from studyai_speech.datasets.base_dataset import DatasetRecord, SpeechDatasetLoader
from studyai_speech.utils.io import read_manifest


class BibleDatasetLoader(SpeechDatasetLoader):
    """Load Bible audio manifests with verse-aware columns."""

    dataset_type = "bible"

    def load(self) -> list[DatasetRecord]:
        """Load a Bible dataset from CSV, TSV, JSON, or JSONL."""
        frame = read_manifest(self.path)
        audio_col = "audio_path" if "audio_path" in frame.columns else "audio"
        text_col = "transcript" if "transcript" in frame.columns else "text"
        base_dir = self.path.parent
        records: list[DatasetRecord] = []
        for row in frame.itertuples(index=False):
            audio = Path(str(getattr(row, audio_col)))
            if not audio.is_absolute():
                audio = base_dir / audio
            verse = getattr(row, "verse", None)
            transcript = str(getattr(row, text_col))
            if verse and not transcript.startswith(str(verse)):
                transcript = f"{verse} {transcript}"
            records.append(
                DatasetRecord(
                    audio_path=str(audio.resolve()),
                    transcript=transcript,
                    language=str(getattr(row, "language", self.language)),
                    speaker_id=str(getattr(row, "speaker_id", "bible")),
                    dataset=self.name,
                    split=self.split,
                )
            )
        return records


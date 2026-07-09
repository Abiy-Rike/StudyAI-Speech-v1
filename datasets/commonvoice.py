"""Mozilla Common Voice dataset loader."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from studyai_speech.datasets.base_dataset import DatasetRecord, SpeechDatasetLoader


class CommonVoiceLoader(SpeechDatasetLoader):
    """Load Common Voice TSV manifests."""

    dataset_type = "common_voice"

    def load(self) -> list[DatasetRecord]:
        """Load Common Voice records from a directory or TSV file."""
        manifest = self.path if self.path.is_file() else self.path / f"{self.split or 'train'}.tsv"
        if not manifest.exists():
            raise FileNotFoundError(f"Common Voice manifest not found: {manifest}")
        frame = pd.read_csv(manifest, sep="\t")
        audio_root = manifest.parent / "clips"
        records: list[DatasetRecord] = []
        for row in frame.itertuples(index=False):
            path_value = getattr(row, "path")
            sentence = getattr(row, "sentence", "")
            speaker = getattr(row, "client_id", None)
            records.append(
                DatasetRecord(
                    audio_path=str((audio_root / path_value).resolve()),
                    transcript=str(sentence),
                    language=self.language,
                    speaker_id=str(speaker) if speaker else None,
                    dataset=self.name,
                    split=self.split,
                )
            )
        return records


"""Dataset abstractions and plugin registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import ClassVar, Iterable

import pandas as pd


@dataclass(frozen=True)
class DatasetRecord:
    """Normalized speech sample metadata."""

    audio_path: str
    transcript: str
    language: str
    speaker_id: str | None = None
    dataset: str | None = None
    split: str | None = None
    duration_seconds: float | None = None
    translation: str | None = None


class SpeechDatasetLoader(ABC):
    """Base class for all dataset plugins."""

    registry: ClassVar[dict[str, type["SpeechDatasetLoader"]]] = {}
    dataset_type: ClassVar[str]

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Register concrete dataset loaders by dataset type."""
        super().__init_subclass__(**kwargs)
        dataset_type = getattr(cls, "dataset_type", None)
        if dataset_type:
            SpeechDatasetLoader.registry[dataset_type] = cls

    def __init__(self, path: str | Path, language: str, name: str | None = None, split: str | None = None):
        self.path = Path(path)
        self.language = language
        self.name = name or self.path.stem
        self.split = split

    @abstractmethod
    def load(self) -> list[DatasetRecord]:
        """Load records from the dataset source."""

    def to_frame(self) -> pd.DataFrame:
        """Return records as a pandas dataframe."""
        return records_to_frame(self.load())


def records_to_frame(records: Iterable[DatasetRecord]) -> pd.DataFrame:
    """Convert records to a stable dataframe schema."""
    return pd.DataFrame([asdict(record) for record in records])


def get_loader(dataset_type: str) -> type[SpeechDatasetLoader]:
    """Return a registered dataset loader class."""
    if dataset_type not in SpeechDatasetLoader.registry:
        known = ", ".join(sorted(SpeechDatasetLoader.registry)) or "none"
        raise KeyError(f"Unknown dataset type '{dataset_type}'. Registered types: {known}")
    return SpeechDatasetLoader.registry[dataset_type]


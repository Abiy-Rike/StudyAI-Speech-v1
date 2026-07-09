"""Dataset loader registry."""

from studyai_speech.datasets.base_dataset import DatasetRecord, SpeechDatasetLoader, get_loader
from studyai_speech.datasets.bible_dataset import BibleDatasetLoader
from studyai_speech.datasets.commonvoice import CommonVoiceLoader
from studyai_speech.datasets.custom_dataset import CustomDatasetLoader, LeyuDatasetLoader

__all__ = [
    "BibleDatasetLoader",
    "CommonVoiceLoader",
    "CustomDatasetLoader",
    "DatasetRecord",
    "LeyuDatasetLoader",
    "SpeechDatasetLoader",
    "get_loader",
]


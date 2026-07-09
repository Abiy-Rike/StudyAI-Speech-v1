"""Dataset validation reports."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from studyai_speech.preprocessing.metadata import enrich_audio_metadata
from studyai_speech.preprocessing.text import normalize_text
from studyai_speech.utils.io import read_manifest, write_json


def validate_manifest(
    frame: pd.DataFrame,
    audio_column: str = "audio_path",
    text_column: str = "transcript",
    language_column: str = "language",
    sample_rate: int = 16000,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Validate a manifest and return row-level issues plus aggregate stats."""
    work = frame.copy()
    work["normalized_transcript"] = work[text_column].fillna("").map(normalize_text)
    work["missing_audio"] = ~work[audio_column].fillna("").map(lambda value: Path(str(value)).exists())
    work["missing_transcript"] = work[text_column].isna()
    work["empty_transcript"] = work["normalized_transcript"].str.len() == 0
    work["duplicate_transcript"] = work["normalized_transcript"].duplicated(keep=False)
    if not work["missing_audio"].all():
        work = enrich_audio_metadata(work, audio_column=audio_column, sample_rate=sample_rate)
    else:
        work["duration_seconds"] = 0.0
        work["source_sample_rate"] = 0
        work["corrupt_audio"] = True
        work["empty_audio"] = True
        work["audio_sha256"] = None
    work["wrong_sample_rate"] = work["source_sample_rate"].fillna(0).astype(int) != sample_rate
    work["wrong_duration"] = (work["duration_seconds"].fillna(0) <= 0.25) | (
        work["duration_seconds"].fillna(0) > 30.0
    )
    work["duplicate_audio"] = work["audio_sha256"].notna() & work["audio_sha256"].duplicated(keep=False)
    transcript_lengths = work["normalized_transcript"].str.len()
    all_text = "".join(work["normalized_transcript"].dropna().astype(str).tolist())
    stats = {
        "rows": int(len(work)),
        "average_duration_seconds": float(work["duration_seconds"].fillna(0).mean()) if len(work) else 0.0,
        "average_transcript_length": float(transcript_lengths.mean()) if len(work) else 0.0,
        "hours_per_language": {
            str(lang): float(group["duration_seconds"].fillna(0).sum() / 3600)
            for lang, group in work.groupby(language_column)
        }
        if language_column in work.columns
        else {},
        "vocabulary_size": int(len(set(all_text.split()))),
        "character_distribution": dict(Counter(all_text)),
        "issues": {
            name: int(work[name].sum())
            for name in [
                "missing_audio",
                "missing_transcript",
                "wrong_sample_rate",
                "wrong_duration",
                "empty_transcript",
                "corrupt_audio",
                "duplicate_transcript",
                "duplicate_audio",
            ]
            if name in work.columns
        },
    }
    return work, stats


def write_validation_reports(validated: pd.DataFrame, stats: dict[str, object], output_dir: str | Path) -> None:
    """Write JSON, CSV, and HTML validation reports."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    write_json(stats, target / "validation.json")
    validated.to_csv(target / "validation.csv", index=False)
    html = validated.to_html(index=False, escape=False)
    (target / "validation.html").write_text(
        f"<html><body><h1>StudyAI-Speech Validation</h1>{html}</body></html>",
        encoding="utf-8",
    )


def main() -> None:
    """CLI entrypoint for validation."""
    parser = argparse.ArgumentParser(description="Validate a StudyAI-Speech manifest.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--audio-column", default="audio_path")
    parser.add_argument("--text-column", default="transcript")
    parser.add_argument("--language-column", default="language")
    args = parser.parse_args()
    frame = read_manifest(args.manifest)
    validated, stats = validate_manifest(
        frame,
        audio_column=args.audio_column,
        text_column=args.text_column,
        language_column=args.language_column,
    )
    write_validation_reports(validated, stats, args.output_dir)


if __name__ == "__main__":
    main()


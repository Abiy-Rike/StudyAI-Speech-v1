"""Speech-to-text and batch transcription."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from studyai_speech.utils.logging import get_logger

LOGGER = get_logger(__name__)


def transcribe(audio: str | Path, model: str = "openai/whisper-small", language: str | None = None) -> str:
    """Transcribe one audio file with a Whisper pipeline."""
    from transformers import pipeline

    pipe = pipeline("automatic-speech-recognition", model=model, device=0)
    generate_kwargs = {"language": language} if language else None
    result = pipe(str(audio), generate_kwargs=generate_kwargs)
    return str(result["text"])


def batch_transcribe(
    manifest: str | Path,
    output: str | Path,
    model: str = "openai/whisper-small",
    audio_column: str = "audio_path",
    language: str | None = None,
) -> Path:
    """Transcribe every audio path in a manifest."""
    frame = pd.read_csv(manifest)
    frame["prediction"] = [transcribe(path, model=model, language=language) for path in frame[audio_column]]
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False)
    return target


def stream_transcribe(chunks: list[str | Path], model: str = "openai/whisper-small", language: str | None = None) -> list[str]:
    """Transcribe an ordered list of streaming audio chunks."""
    return [transcribe(chunk, model=model, language=language) for chunk in chunks]


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Run Whisper speech-to-text.")
    parser.add_argument("--model", default="openai/whisper-small")
    parser.add_argument("--audio")
    parser.add_argument("--manifest")
    parser.add_argument("--output")
    parser.add_argument("--language")
    args = parser.parse_args()
    if args.manifest:
        if not args.output:
            raise ValueError("--output is required with --manifest")
        path = batch_transcribe(args.manifest, args.output, model=args.model, language=args.language)
        LOGGER.info("Wrote transcriptions to %s", path)
    elif args.audio:
        print(transcribe(args.audio, model=args.model, language=args.language))
    else:
        raise ValueError("Provide --audio or --manifest")


if __name__ == "__main__":
    main()


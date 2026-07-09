"""Speech translation inference."""

from __future__ import annotations

from pathlib import Path


def speech_translate(
    audio: str | Path,
    model: str = "openai/whisper-small",
    source_language: str | None = None,
) -> str:
    """Translate speech to English with Whisper."""
    from transformers import pipeline

    pipe = pipeline("automatic-speech-recognition", model=model, device=0)
    generate_kwargs = {"task": "translate"}
    if source_language:
        generate_kwargs["language"] = source_language
    return str(pipe(str(audio), generate_kwargs=generate_kwargs)["text"])


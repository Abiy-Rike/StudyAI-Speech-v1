"""Text-to-speech inference."""

from __future__ import annotations

import argparse
from pathlib import Path


def synthesize(
    text: str,
    output: str | Path,
    model_name: str = "tts_models/multilingual/multi-dataset/xtts_v2",
    speaker_wav: str | Path | None = None,
    language: str = "en",
) -> Path:
    """Synthesize speech with XTTS-v2."""
    try:
        from TTS.api import TTS
    except Exception as exc:
        raise RuntimeError("Install XTTS support with: python -m pip install -e '.[tts]'") from exc
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    tts = TTS(model_name=model_name, progress_bar=True)
    tts.tts_to_file(text=text, speaker_wav=str(speaker_wav) if speaker_wav else None, language=language, file_path=str(target))
    return target


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Run XTTS-v2 text-to-speech.")
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-name", default="tts_models/multilingual/multi-dataset/xtts_v2")
    parser.add_argument("--speaker-wav")
    parser.add_argument("--language", default="en")
    args = parser.parse_args()
    synthesize(args.text, args.output, args.model_name, args.speaker_wav, args.language)


if __name__ == "__main__":
    main()


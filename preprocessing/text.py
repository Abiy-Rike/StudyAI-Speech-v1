"""Text normalization for Amharic and English speech corpora."""

from __future__ import annotations

import html
import re
import unicodedata


AMHARIC_PUNCTUATION = {
    "።": ".",
    "፣": ",",
    "፤": ";",
    "፥": ":",
    "፦": ":",
    "፧": "?",
    "፨": ".",
}

QUOTE_MAP = str.maketrans(
    {
        "“": '"',
        "”": '"',
        "„": '"',
        "«": '"',
        "»": '"',
        "‘": "'",
        "’": "'",
        "`": "'",
        "´": "'",
    }
)


def normalize_text(text: str, lowercase_english: bool = False, normalize_verses: bool = True) -> str:
    """Normalize transcript text while preserving Unicode content."""
    value = html.unescape(str(text))
    value = re.sub(r"<[^>]+>", " ", value)
    value = unicodedata.normalize("NFC", value)
    value = value.translate(QUOTE_MAP)
    for source, target in AMHARIC_PUNCTUATION.items():
        value = value.replace(source, target)
    if normalize_verses:
        value = re.sub(r"\b\d{1,3}[:፥]\d{1,3}\b", " ", value)
        value = re.sub(r"^\s*\d+[\).\-\s]+", " ", value)
    value = re.sub(r"\s+([,.;:?!])", r"\1", value)
    value = re.sub(r"([,.;:?!])([^\s])", r"\1 \2", value)
    value = re.sub(r"\s+", " ", value).strip()
    if lowercase_english:
        value = "".join(char.lower() if "A" <= char <= "Z" else char for char in value)
    return value


def remove_duplicate_sentences(sentences: list[str]) -> list[str]:
    """Return normalized sentences in first-seen order."""
    seen: set[str] = set()
    unique: list[str] = []
    for sentence in sentences:
        normalized = normalize_text(sentence)
        key = normalized.casefold()
        if normalized and key not in seen:
            seen.add(key)
            unique.append(normalized)
    return unique


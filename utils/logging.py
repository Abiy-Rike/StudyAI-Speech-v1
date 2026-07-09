"""Rich logging helpers."""

from __future__ import annotations

import logging
from typing import Optional

from rich.logging import RichHandler


def get_logger(name: str = "studyai_speech", level: int = logging.INFO) -> logging.Logger:
    """Return a configured Rich logger without adding duplicate handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not any(isinstance(handler, RichHandler) for handler in logger.handlers):
        handler = RichHandler(rich_tracebacks=True, markup=True, show_time=True)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def configure_logging(level: Optional[str] = None) -> None:
    """Configure package-wide logging verbosity."""
    numeric_level = getattr(logging, (level or "INFO").upper(), logging.INFO)
    get_logger(level=numeric_level)


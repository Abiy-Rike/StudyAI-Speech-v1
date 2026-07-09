"""Inference benchmarking utilities."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BenchmarkResult:
    """Runtime benchmark result."""

    seconds: float
    items: int
    items_per_second: float


def benchmark(function: Callable[..., Any], items: list[Any]) -> BenchmarkResult:
    """Benchmark a callable over a list of items."""
    start = time.perf_counter()
    for item in items:
        function(item)
    elapsed = time.perf_counter() - start
    return BenchmarkResult(elapsed, len(items), len(items) / elapsed if elapsed > 0 else 0.0)


"""Baseline and optimized frequency aggregation implementations."""

from __future__ import annotations

from collections import Counter
from typing import Iterable


def count_naive(values: list[str]) -> dict[str, int]:
    """Count each distinct value by repeatedly scanning the full list."""
    return {value: values.count(value) for value in set(values)}


def count_optimized(values: Iterable[str]) -> dict[str, int]:
    """Count values in one pass."""
    return dict(Counter(values))

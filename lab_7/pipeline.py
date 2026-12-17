"""CSV annotation filtering before and after optimization."""

from collections.abc import Iterable


def baseline_filter(
    rows: Iterable[tuple[str, str]], allowed: list[str]
) -> list[tuple[str, str]]:
    return [row for row in rows if row[1] in allowed]


def optimized_filter(
    rows: Iterable[tuple[str, str]], allowed: list[str]
) -> list[tuple[str, str]]:
    allowed_set = set(allowed)
    return [row for row in rows if row[1] in allowed_set]

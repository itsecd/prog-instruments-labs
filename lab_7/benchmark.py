"""Измерения исходного и оптимизированного вариантов на одном CSV."""

import argparse
import cProfile
import csv
import platform
import pstats
from datetime import date
from pathlib import Path
from statistics import median
from time import perf_counter

from checksum import calculate_checksum
from validate import PATTERNS, invalid_rows

REPEATS = 10


def is_valid(field: str, value: str) -> bool:
    """Сначала проверяем формат, для даты дополнительно проверяем календарь."""
    if not PATTERNS[field].fullmatch(value):
        return False
    if field == "date":
        try:
            date.fromisoformat(value)
        except ValueError:
            return False
    return True


def original_rows(path: Path) -> list[int]:
    """Вернуть номера ошибочных строк, считая с нуля после заголовка."""
    errors = []
    with path.open(encoding="utf-16", newline="") as file:
        reader = csv.reader(file, delimiter=";")
        fields = next(reader, [])
        if len(fields) != len(PATTERNS) or set(fields) != PATTERNS.keys():
            raise ValueError("Заголовок не соответствует варианту 24")

        for number, row in enumerate(reader):
            if len(row) != len(fields) or any(
                not is_valid(field, value) for field, value in zip(fields, row, strict=True)
            ):
                errors.append(number)
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    path = parser.parse_args().csv

    # Прогрев обеих версий и проверка всех номеров, включая порядок.
    reference = original_rows(path)
    if reference != invalid_rows(path):
        raise ValueError("Списки ошибочных строк не совпадают")

    print(f"Python {platform.python_version()}, {platform.system()}, {path.name}")
    print(f"Ошибочных строк: {len(reference)}, сумма: {calculate_checksum(reference)}")
    versions = {"До": original_rows, "После": invalid_rows}
    times = {name: [] for name in versions}
    for run in range(REPEATS):
        order = list(versions) if run % 2 == 0 else list(reversed(versions))
        for name in order:
            start = perf_counter()
            result = versions[name](path)
            times[name].append((perf_counter() - start) * 1000)
            if result != reference:
                raise ValueError("Результат изменился при повторном запуске")

    for name, function in versions.items():
        print(f"\n{name}, время в мс:", " ".join(f"{t:.2f}" for t in times[name]))
        print(f"Медиана: {median(times[name]):.2f} мс")
        profile = cProfile.Profile()
        profile.runcall(function, path)
        pstats.Stats(profile).strip_dirs().sort_stats("tottime").print_stats(12)

    print(f"Ускорение: {median(times['До']) / median(times['После']):.2f} раза")


if __name__ == "__main__":
    main()

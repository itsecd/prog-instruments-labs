"""Reproducible Expense Tracker performance benchmark."""

import argparse
import cProfile
import csv
import hashlib
import io
import platform
import pstats
import statistics
import tempfile
import time
import tracemalloc
from contextlib import redirect_stdout
from pathlib import Path

import expense_tracker as tracker


def generate_data(path: Path, rows: int) -> None:
    categories = ("Food", "Transport", "Rent", "Health", "Other")

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(tracker.CSV_FIELDS)

        for i in range(rows):
            writer.writerow(
                (
                    f"2025-{i % 12 + 1:02d}-{i % 28 + 1:02d}",
                    f"{(i % 10000 + 1) / 100:.2f}",
                    categories[i % len(categories)],
                    f"Expense {i}",
                )
            )


def run_summary(group: str) -> str:
    output = io.StringIO()

    with redirect_stdout(output):
        tracker.cmd_summary(argparse.Namespace(by=group))

    return output.getvalue()


def benchmark(group: str, repeats: int) -> None:
    print(f"\n{'=' * 60}")
    print(f"SUMMARY BY {group.upper()}")
    print("=" * 60)

    run_summary(group)
    timings = []

    for _ in range(repeats):
        start = time.perf_counter()
        run_summary(group)
        timings.append(time.perf_counter() - start)

    print(f"Runs: {repeats}")
    print(f"Median time: {statistics.median(timings):.6f} s")
    print(f"Minimum time: {min(timings):.6f} s")
    print(f"Maximum time: {max(timings):.6f} s")

    tracemalloc.start()
    try:
        result = run_summary(group)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    print(f"Peak Python memory: {peak / 1024**2:.2f} MiB")
    print(f"Output SHA256: {hashlib.sha256(result.encode()).hexdigest()}")

    profiler = cProfile.Profile()
    profiler.runcall(run_summary, group)

    print("\nCPU PROFILE: CUMULATIVE TIME")
    pstats.Stats(profiler).strip_dirs().sort_stats(
        "cumulative"
    ).print_stats(15)

    print("\nCPU PROFILE: INTERNAL TIME")
    pstats.Stats(profiler).strip_dirs().sort_stats(
        "tottime"
    ).print_stats(15)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=200_000)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    if args.rows < 1 or args.repeats < 1:
        parser.error("Rows and repeats must be positive")

    print(f"Python: {platform.python_version()}")
    print(f"Platform: {platform.platform()}")
    print(f"Architecture: {platform.machine()}")
    print(f"Dataset rows: {args.rows}")

    original_path = tracker.DATA_FILE

    try:
        with tempfile.TemporaryDirectory() as directory:
            tracker.DATA_FILE = Path(directory) / "expenses.csv"
            generate_data(tracker.DATA_FILE, args.rows)

            for group in ("category", "month"):
                benchmark(group, args.repeats)
    finally:
        tracker.DATA_FILE = original_path


if __name__ == "__main__":
    main()

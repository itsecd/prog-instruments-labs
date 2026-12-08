"""Profile CSV validation independently of CLI parsing and JSON output."""

import cProfile
import gc
import platform
import pstats
import statistics
import time
import tracemalloc

from checksum import calculate_checksum
from main import BASE_DIR, validate_csv

DATA = BASE_DIR / "26.csv"
REPEATS = 15


def main() -> None:
    """Measure elapsed time, Python allocations and call costs in separate runs."""
    expected = validate_csv(DATA)  # Warm up imports, regexes and the file cache.
    checksum = calculate_checksum(expected.invalid_rows.copy())
    if checksum != "bd74879b1889a27178f3e49b3a52c4dc" or expected.row_count != 10_000:
        raise ValueError("Unexpected validation result for variant 26")

    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        result = validate_csv(DATA)
        times.append((time.perf_counter() - start) * 1000)
        if result != expected:
            raise ValueError("Validation results changed between runs")
        del result

    gc.collect()
    tracemalloc.start()
    try:
        validate_csv(DATA)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    print(
        platform.python_implementation(), platform.python_version(), platform.platform()
    )
    print(f"Input: {DATA.name}, {DATA.stat().st_size} bytes, {expected.row_count} rows")
    print(f"Invalid rows: {len(expected.invalid_rows)}, checksum: {checksum}")
    print(f"Errors by field: {expected.errors_by_field}")
    print(f"Elapsed time (ms), {REPEATS} runs:", ", ".join(f"{t:.3f}" for t in times))
    print(f"Median: {statistics.median(times):.3f} ms")
    print(f"Peak traced Python allocations: {peak} bytes")

    profiler = cProfile.Profile()
    profiler.runcall(validate_csv, DATA)
    stats = pstats.Stats(profiler).strip_dirs()
    stats.sort_stats(pstats.SortKey.CUMULATIVE).print_stats(12)
    stats.sort_stats(pstats.SortKey.TIME).print_stats(10)


if __name__ == "__main__":
    main()

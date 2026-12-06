"""Profiling script using cProfile and tracemalloc."""

import cProfile
import pstats
import time
import tracemalloc

from collisions import run_experiment_series

BITS = 12
EXPERIMENTS = 150


def run_benchmark() -> tuple[float, float]:
    """Run benchmark and return elapsed time (sec) and peak RAM (KB)."""
    tracemalloc.start()
    start_time = time.perf_counter()

    results = run_experiment_series(BITS, EXPERIMENTS)

    elapsed = time.perf_counter() - start_time
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    peak_kb = peak_bytes / 1024
    avg_attempts = sum(results) / len(results)
    print(
        f"Completed {EXPERIMENTS} experiments ({BITS} bits): "
        f"time={elapsed:.3f}s, peak_ram={peak_kb:.2f}KB, avg_attempts={avg_attempts:.1f}"
    )
    return elapsed, peak_kb


def main() -> None:
    print("=== Running cProfile ===")
    profiler = cProfile.Profile()
    profiler.enable()

    elapsed, peak_kb = run_benchmark()

    profiler.disable()
    stats = pstats.Stats(profiler).sort_stats("cumulative")
    print("\n--- Top 10 functions by cumulative time ---")
    stats.print_stats(10)


if __name__ == "__main__":
    main()
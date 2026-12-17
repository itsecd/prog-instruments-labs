"""Run a reproducible cProfile comparison."""

import cProfile
import pstats
from pathlib import Path

from pipeline import baseline_filter, optimized_filter


def profile(function, rows, allowed, output: Path) -> None:
    profiler = cProfile.Profile()
    profiler.enable()
    function(rows, allowed)
    profiler.disable()
    with output.open("w", encoding="utf-8") as stream:
        pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(15)


if __name__ == "__main__":
    rows = [(str(i), f"track-{i % 10000}") for i in range(100000)]
    allowed = [f"track-{i}" for i in range(5000)]
    profile(baseline_filter, rows, allowed, Path("before.txt"))
    profile(optimized_filter, rows, allowed, Path("after.txt"))
    print("Wrote before.txt and after.txt")

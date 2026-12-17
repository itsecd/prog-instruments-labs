"""Profile a callable without dynamic code execution."""

import cProfile
import pstats
from collections.abc import Callable
from pathlib import Path


def profile(function: Callable[[], object], output: Path = Path("profile.txt")) -> None:
    profiler = cProfile.Profile()
    profiler.runcall(function)
    with output.open("w", encoding="utf-8") as stream:
        pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(30)

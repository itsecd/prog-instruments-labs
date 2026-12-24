"""Профайлинг исходной (медленной) версии."""

import cProfile
import pstats
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app_original import run


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    profiler = cProfile.Profile()
    profiler.enable()
    run(n_orders=n)
    profiler.disable()

    stats = pstats.Stats(profiler).sort_stats("cumulative")
    stats.print_stats(20)


if __name__ == "__main__":
    main()
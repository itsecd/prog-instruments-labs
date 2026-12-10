import cProfile
import pstats
import tracemalloc
from statistics import median
from time import perf_counter

from collatz import longest_collatz


def main():
    limit = 100_000
    times = []
    for _ in range(3):
        start = perf_counter()
        result = longest_collatz(limit)
        times.append(perf_counter() - start)
    print(f"Limit: {limit}; result: {result}")
    print(f"Median time: {median(times):.6f} s")

    profiler = cProfile.Profile()
    profiler.runcall(longest_collatz, limit)
    pstats.Stats(profiler).strip_dirs().sort_stats("tottime").print_stats(10)

    tracemalloc.start()
    longest_collatz(limit)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"Peak Python allocations: {peak / 1024:.2f} KiB")


if __name__ == "__main__":
    main()

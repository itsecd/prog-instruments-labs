"""Сравнительный бенчмарк original vs optimized."""

import time
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import app_original
import app_optimized


def time_run(module, n_orders, repeats=3):
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        module.run(n_orders=n_orders)
        elapsed = time.perf_counter() - start
        if elapsed < best:
            best = elapsed
    return best


def main():
    sizes = [int(x) for x in sys.argv[1:]] or [2000, 8000]

    print(f"{'n_orders':>10} | {'original (s)':>14} | {'optimized (s)':>14} | {'speedup':>10}")
    print("-" * 58)
    for n in sizes:
        t_orig = time_run(app_original, n)
        t_opt = time_run(app_optimized, n)
        speedup = t_orig / t_opt if t_opt > 0 else float("inf")
        print(f"{n:>10} | {t_orig:>14.4f} | {t_opt:>14.4f} | {speedup:>9.1f}x")


if __name__ == "__main__":
    main()
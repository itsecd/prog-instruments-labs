"""Run with python lab_7/benchmark.py."""
import cProfile
import pstats
import sys
import tracemalloc
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import baseline


def generate(path):
    with path.open("w", encoding="utf-16") as out:
        print(*baseline.PATTERNS, "longitude", sep=";", file=out)
        for i in range(30000):
            row = [f"+7-(111)-222-{i // 100 % 100:02}-{i % 100:02}", "1.81",
                   f"{i:011}", "12-34/56", "Инженер", "AB+", "1234-5678",
                   "ru-ru", "2025-03-01", f"{i % 180}.25"]
            if i % 10 == 0:
                row[(i // 10) % 10] = "?"
            print(*row, sep=";", file=out)


def measure(path, modules):
    expected = baseline.validate_csv(path)
    times = {m: [] for m in modules}
    for i in range(7):
        for module in modules[::1 if i % 2 == 0 else -1]:
            start = perf_counter()
            result = module.validate_csv(path)
            times[module].append(perf_counter() - start)
            if result != expected:
                raise RuntimeError("Different validation results")
    for module in modules:
        tracemalloc.start()
        module.validate_csv(path)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        print(module.__name__, "median seconds", round(median(times[module]), 5),
              "peak KiB", round(peak / 1024, 1))
        profiler = cProfile.Profile()
        profiler.runcall(module.validate_csv, path)
        pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(9)


if __name__ == "__main__":
    print(sys.version)
    modules = [baseline]
    if Path(__file__).with_name("optimized.py").exists():
        import optimized
        modules.append(optimized)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "data.csv"
        generate(path)
        measure(path, modules)

import cProfile
import importlib.util
import os
import pstats
import sys
import time
import tracemalloc
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def find_module_file(stem):
    exact = BASE_DIR / f"{stem}.py"
    if exact.exists():
        return exact
    for candidate in BASE_DIR.glob(f"{stem}*.py*"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Не найден файл модуля {stem} в {BASE_DIR}")


def load_module(name, stem):
    path = find_module_file(stem)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Не удалось загрузить модуль {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


slow_mod = load_module("slow_validator", "slow_validator")
fast_mod = load_module("fast_validator", "fast_validator")

slow_main = slow_mod.main
fast_main = fast_mod.main


def profile_function(func, name, output_file):
    tracemalloc.start()
    start = time.perf_counter()

    profiler = cProfile.Profile()
    profiler.enable()
    func()
    profiler.disable()

    elapsed = time.perf_counter() - start
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    with open(output_file, "w", encoding="utf-8") as f:
        stats = pstats.Stats(profiler, stream=f).sort_stats("cumtime")
        stats.print_stats(20)

    print(f"{name}: {elapsed:.4f} sec, peak memory: {peak / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    profile_function(slow_main, "SLOW", "profile_before.txt")
    profile_function(fast_main, "FAST", "profile_after.txt")

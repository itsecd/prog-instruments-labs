"""Профилирование исходной нагрузки лабораторной работы."""

import argparse
import contextlib
import cProfile
import importlib.util
import io
import platform
import pstats
from pathlib import Path
from statistics import median
from timeit import repeat

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def load_application(source):
    spec = importlib.util.spec_from_file_location("profiled_lab", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def profile(function, name):
    """Показать функции с максимальным собственным временем."""
    profiler = cProfile.Profile()
    profiler.runcall(function)
    stats = pstats.Stats(profiler).strip_dirs().sort_stats("tottime")
    print(f"\n--- {name}: cProfile (top 15 by self time) ---")
    stats.print_stats(15)
    print("Lagrange function:")
    stats.print_stats("lagrange")


def benchmark(function, name, number, repeats=7):
    """Медиана независимых замеров без накладных расходов cProfile."""
    samples = [elapsed / number for elapsed in repeat(
        function, number=number, repeat=repeats
    )]
    print(f"{name}: median={median(samples) * 1000:.4f} ms")
    print("Samples (ms): " + ", ".join(f"{x*1000:.4f}" for x in samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path,
        default=Path(__file__).with_name("lab5.py")
    )
    args = parser.parse_args()
    app = load_application(args.source.resolve())

    # Agg не открывает окна; show и вывод не ждут действий пользователя.
    # Создание графиков и tight_layout остаются частью полной нагрузки.
    plt.show = lambda: None

    def full_run():
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                app.main()
            finally:
                plt.close("all")

    print(f"Python {platform.python_version()}, NumPy {np.__version__}, "
          f"Matplotlib {matplotlib.__version__}")
    print(f"Platform: {platform.system()} {platform.machine()}")
    curves = app.calculate_curves()
    points = len(curves[0]) + len(curves[4]) + sum(
        len(curve) for _, curve in curves[8]
    )
    print(f"Interpolation points in one run: {points}")

    # Прогрев импорта, численных библиотек и рендерера.
    full_run()
    profile(app.calculate_curves, "Numerical calculations")
    profile(full_run, "Full application (headless)")
    print("\n--- Timing (without profiler) ---")
    benchmark(app.calculate_curves, "Numerical calculations", number=10)
    benchmark(full_run, "Full application (headless)", number=1)


if __name__ == "__main__":
    main()

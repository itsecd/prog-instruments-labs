"""Профилирование численного интегрирования из лабораторной №6.

Запуск:  python profile_lab.py before   (до оптимизации)
         python profile_lab.py after    (после оптимизации, со сравнением)
Результат дописывается в profiling_report.txt.
"""
import cProfile
import io
import json
import platform
import pstats
import sys
import time
import tracemalloc
from datetime import datetime

import numpy as np

import lab6_vm as lab

A, B = 0.0, 2.0
N = 1_000_000
REPEATS = 3
REPORT = "profiling_report.txt"
MARKER = "# timings-json: "
EXACT = float(np.arctan(2.0))
TASKS = (
    ("simpson", lambda: lab.simpson(lab.f, A, B, N)),
    ("trapezoidal", lambda: lab.trapezoidal(lab.f, A, B, N)),
    ("rectangle_mid", lambda: lab.rectangle_mid(lab.f, A, B, N)),
)


def measure(func):
    """Среднее время вызова (с) и последнее значение."""
    func()
    start = time.perf_counter()
    for _ in range(REPEATS):
        value = func()
    return (time.perf_counter() - start) / REPEATS, float(value)


def run_tasks():
    for _ in range(REPEATS):
        for _, func in TASKS:
            func()


def read_before():
    """Достать числа из секции BEFORE, если она уже есть в отчёте."""
    try:
        with open(REPORT, encoding="utf-8") as fh:
            for line in fh:
                if line.startswith(MARKER):
                    return json.loads(line[len(MARKER):])
    except FileNotFoundError:
        return None
    return None


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "before"
    timings, errors = {}, {}
    for name, func in TASKS:
        timings[name], value = measure(func)
        errors[name] = abs(value - EXACT)

    tracemalloc.start()
    start = time.perf_counter()
    run_tasks()
    total = time.perf_counter() - start
    peak_mb = tracemalloc.get_traced_memory()[1] / 1024 / 1024
    tracemalloc.stop()

    profiler = cProfile.Profile()
    profiler.enable()
    run_tasks()
    profiler.disable()
    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).sort_stats("tottime").print_stats(8)
    profile_text = "\n".join(stream.getvalue().splitlines()[4:])

    lines = ["=" * 70,
             f"{label.upper()}  {datetime.now():%Y-%m-%d %H:%M}  "
             f"Python {platform.python_version()}, numpy {np.__version__}",
             f"интеграл 1/(1+x^2) на [{A}, {B}], n = {N}, "
             f"повторов на метод: {REPEATS}",
             "-" * 70,
             f"{'метод':<16}{'время, мс':>12}{'|ошибка| к arctg(2)':>24}"]
    for name, _ in TASKS:
        lines.append(f"{name:<16}{timings[name] * 1000:>12.2f}"
                     f"{errors[name]:>24.2e}")
    lines += [f"всего ({REPEATS} повтора x {len(TASKS)} метода): "
              f"{total:.3f} c",
              f"пик RAM (tracemalloc): {peak_mb:.2f} MB",
              MARKER + json.dumps({"time": timings, "total": total,
                                   "peak_mb": peak_mb}),
              "", "cProfile, top-8 по tottime:", profile_text, ""]

    before = read_before() if label == "after" else None
    if before:
        lines += ["-" * 70, "ИТОГ: до -> после",
                  f"{'метод':<16}{'до, мс':>10}{'после, мс':>12}"
                  f"{'ускорение':>12}"]
        for name, _ in TASKS:
            old = before["time"][name]
            lines.append(f"{name:<16}{old * 1000:>10.2f}"
                         f"{timings[name] * 1000:>12.2f}"
                         f"{'x' + format(old / timings[name], '.1f'):>12}")
        lines += [f"суммарно: {before['total']:.3f} c -> {total:.3f} c "
                  f"(x{before['total'] / total:.1f})",
                  f"пик RAM: {before['peak_mb']:.2f} MB -> {peak_mb:.2f} MB "
                  f"({(peak_mb / before['peak_mb'] - 1) * 100:+.0f}%)", ""]

    with open(REPORT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

import cProfile
import io
import platform
import pstats
from collections.abc import Callable
from pathlib import Path
from statistics import median
from time import perf_counter

import baseline
import numpy as np
import optimized
from baseline import FloatArray

REPEATS = 7
Calculation = Callable[[FloatArray, FloatArray, FloatArray], FloatArray]


def profile(
    function: Calculation, data: tuple[FloatArray, FloatArray, FloatArray]
) -> str:
    profiler = cProfile.Profile()
    profiler.runcall(function, *data)
    output = io.StringIO()
    stats = pstats.Stats(profiler, stream=output)
    stats.strip_dirs().sort_stats("time").print_stats(8)
    return output.getvalue().strip()


def benchmark(count: int) -> str:
    nodes, values = baseline.sample_function(15)
    grid = np.linspace(-1.0, 1.0, count, dtype=np.float64)
    data = (grid, nodes, values)
    original = baseline.interpolate(*data)
    improved = optimized.interpolate(*data)
    np.testing.assert_allclose(
        improved, original, rtol=1e-12, atol=1e-12, equal_nan=False
    )
    error = np.max(np.abs(original - improved))
    functions = [baseline.interpolate, optimized.interpolate]
    times: list[list[float]] = [[], []]
    for trial in range(REPEATS):
        for index in (0, 1) if trial % 2 == 0 else (1, 0):
            start = perf_counter()
            functions[index](*data)
            times[index].append(1000 * (perf_counter() - start))
    before, after = map(median, times)
    lines = [
        f"Точек на сетке: {count}",
        f"До (мс): {before:.4f}",
        f"После (мс): {after:.4f}",
        f"Ускорение: {before / after:.2f}x",
        f"Максимальная абсолютная разница: {error:.3e}",
    ]
    for label, series in zip(("До", "После"), times):
        lines.append(f"{label}, замеры (мс): " + ", ".join(f"{t:.4f}" for t in series))
    if count == 10001:
        for label, function in zip(("До", "После"), functions):
            lines.extend(["", f"cProfile — {label}", profile(function, data)])
    return "\n".join(lines)


def main() -> None:
    header = (
        f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, "
        f"NumPy {np.__version__}\n15 узлов, интервал [-1, 1], медиана из {REPEATS} запусков"
    )
    report = "\n\n".join([header, benchmark(300), benchmark(10001)])
    Path(__file__).with_name("results.txt").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

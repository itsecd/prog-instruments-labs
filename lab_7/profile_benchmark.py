import cProfile
import io
import os
import pstats
import random
import sys
import time
import tracemalloc

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

import collision
import data_processing

try:
    import gui
    HAS_GUI = True
except ImportError:
    HAS_GUI = False


def profile_callable(label: str, func, suppress_stdio: bool = False) -> None:
    """Запускает замер реального времени, cProfile (CPU) и tracemalloc (RAM) для функции."""
    devnull = open(os.devnull, "w", encoding="utf-8") if suppress_stdio else None
    orig_stdout, orig_stderr = sys.stdout, sys.stderr

    try:
        if suppress_stdio and devnull is not None:
            sys.stdout = devnull
            sys.stderr = devnull

        # Прогревочный запуск (исключаем разовые ленивые импорты стандартной библиотеки)
        random.seed(42)
        func()

        # Замер чистого времени выполнения (без накладных расходов cProfile)
        random.seed(42)
        t0 = time.perf_counter()
        func()
        wall_time = time.perf_counter() - t0

        # Замер CPU (cProfile) и аллокаций памяти (tracemalloc)
        random.seed(42)
        tracemalloc.start()
        profiler = cProfile.Profile()
        t_prof_start = time.perf_counter()
        profiler.enable()
        func()
        profiler.disable()
        prof_time = time.perf_counter() - t_prof_start
        current_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    finally:
        sys.stdout, sys.stderr = orig_stdout, orig_stderr
        if devnull is not None:
            devnull.close()

    stats_stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stats_stream).strip_dirs().sort_stats("tottime")
    stats.print_stats(10)

    print(f"=== {label} ===")
    print(f"Чистое время (perf_counter): {wall_time:.5f} с")
    print(f"Время под cProfile:          {prof_time:.5f} с")
    print(f"Текущая память (tracemalloc): {current_mem / 1024:.2f} КБ")
    print(f"Пиковая память (tracemalloc): {peak_mem / 1024:.2f} КБ")
    print(stats_stream.getvalue())


def main() -> None:
    data_path = os.path.join(CURRENT_DIR, "data_without_salt.json")
    data = data_processing.load_json(data_path)

    profile_callable(
        "CLI: collision.run_collision_brute (10 000 попыток SHA-256)",
        lambda: collision.run_collision_brute("user2", data),
        suppress_stdio=True,
    )

    if HAS_GUI:
        def run_gui_worker() -> None:
            worker = gui.BruteForceWorker("user2", data)
            worker.run()

        profile_callable(
            "GUI: gui.BruteForceWorker.run (100 000 попыток SHA-256)",
            run_gui_worker,
            suppress_stdio=False,
        )


if __name__ == "__main__":
    main()

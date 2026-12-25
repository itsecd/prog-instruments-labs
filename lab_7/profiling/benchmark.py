import cProfile
import pstats
import statistics
import time
import tracemalloc
from pathlib import Path

from checksum import calculate_checksum
from validator import validate_file


DATA_PATH = Path(__file__).with_name("23.csv")
RUNS = 21


def run_validation():
    return validate_file(DATA_PATH)


def main():
    run_validation()  # прогрев перед замерами

    times = []
    expected_result = None

    for _ in range(RUNS):
        start = time.perf_counter()
        invalid_rows, errors = run_validation()
        times.append((time.perf_counter() - start) * 1000)

        current_result = (invalid_rows, errors)
        if expected_result is None:
            expected_result = current_result
        elif current_result != expected_result:
            raise RuntimeError("Результаты проверки отличаются между запусками")

    checksum = calculate_checksum(invalid_rows.copy())

    print(f"Строк с ошибками: {len(invalid_rows)}")
    print(f"Контрольная сумма: {checksum}")
    print(f"Замеров времени: {RUNS}")
    print(f"Время по запускам, мс: {', '.join(f'{value:.2f}' for value in times)}")
    print(f"Медиана времени, мс: {statistics.median(times):.2f}")

    tracemalloc.start()
    run_validation()
    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"Пиковая память: {peak_memory / (1024 * 1024):.2f} MiB")

    profiler = cProfile.Profile()
    profiler.runcall(run_validation)

    print("\nПрофиль cProfile:")
    pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(15)


if __name__ == "__main__":
    main()
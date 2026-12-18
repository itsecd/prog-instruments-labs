import argparse
import time
import tracemalloc

from lab_1_original import open_file, extract_surnames, save_surnames_in_file


def profile_memory(input_file, output_file):
    tracemalloc.start()
    start = time.perf_counter()

    text = open_file(argparse.Namespace(filename=input_file))
    surnames = extract_surnames(text)
    surnames.sort()
    save_surnames_in_file(output_file, surnames)

    elapsed = time.perf_counter() - start
    current, peak = tracemalloc.get_traced_memory()

    print("\n--- Результаты профилирования RAM ---")
    print(f"Текущее выделение: {current / 1024 / 1024:.2f} MB")
    print(f"Пиковое выделение: {peak / 1024 / 1024:.2f} MB")
    print(f"Время выполнения: {elapsed:.3f} сек.")

    tracemalloc.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file")
    parser.add_argument("output_file")
    args = parser.parse_args()

    profile_memory(args.input_file, args.output_file)

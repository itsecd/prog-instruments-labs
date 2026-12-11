import cProfile
import pstats
import io
import os
import csv


def create_annotation_csv_old(image_paths: list[str], annotation_file: str, directory: str) -> None:
    with open(annotation_file, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Absolute Path", "Relative Path"])
        for path in image_paths:
            abs_path = os.path.abspath(os.path.join(directory, path))
            rel_path = os.path.join(directory, path)
            writer.writerow([abs_path, rel_path])


def create_annotation_csv_new(image_paths: list[str], annotation_file: str, directory: str) -> None:
    with open(annotation_file, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Absolute Path", "Relative Path"])
        rows = (
            (os.path.abspath(os.path.join(directory, path)), os.path.join(directory, path))
            for path in image_paths
        )
        writer.writerows(rows)


def create_annotation_csv_optimized(image_paths: list[str], annotation_file: str, directory: str) -> None:
    abs_dir = os.path.abspath(directory)
    with open(annotation_file, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Absolute Path", "Relative Path"])
        rows = (
            (os.path.join(abs_dir, path), os.path.join(directory, path))
            for path in image_paths
        )
        writer.writerows(rows)


def run_profiling(func, image_paths, filename):
    print(f"\n--- Профилирование: {func.__name__} ({len(image_paths)} строк) ---")
    pr = cProfile.Profile()
    pr.enable()
    func(image_paths, filename, "fake_directory")
    pr.disable()

    s = io.StringIO()
    sortby = pstats.SortKey.TIME
    ps = pstats.Stats(pr, stream=s).sort_stats(sortby)
    ps.print_stats(5)
    print(s.getvalue())


if __name__ == "__main__":
    N = 1_000_000
    image_paths = [f"image_{i}.jpg" for i in range(N)]

    run_profiling(create_annotation_csv_old, image_paths, "test_annotation_old.csv")
    run_profiling(create_annotation_csv_new, image_paths, "test_annotation_new.csv")
    # Добавляем запуск новой оптимизированной функции
    run_profiling(create_annotation_csv_optimized, image_paths, "test_annotation_optimized.csv")
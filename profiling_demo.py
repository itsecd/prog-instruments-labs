"""Measure the real, local CSV stage of main.py on a reproducible dataset."""
import argparse
import base64
import cProfile
import csv
import platform
import pstats
import statistics
import tempfile
import time
import tracemalloc
from pathlib import Path

from main import COLORS, write_annotation

# Valid 1 x 1 PNG; annotation only handles filenames, not pixel contents.
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/AAX+Av4N70a4AAAAAElFTkSuQmCC"
)


def make_dataset(root: Path, count: int) -> list[Path]:
    paths = []
    for index in range(count):
        folder = root / COLORS[index % len(COLORS)]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{index:05d}.png"
        path.write_bytes(PNG)
        paths.append(path)
    return sorted(paths)


def verify(root: Path, destination: Path, expected: list[Path]) -> None:
    with destination.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        assert next(reader) == ["color", "absolute_path", "relative_path"]
        rows = list(reader)
    assert rows == [
        [path.relative_to(root).parts[0], str(path.resolve()),
         str(path.relative_to(root))]
        for path in expected
    ], "CSV content or ordering changed"


def run_benchmark(count: int, repeats: int) -> None:
    with tempfile.TemporaryDirectory(prefix="lab7_") as folder:
        root = Path(folder) / "football_images"
        root.mkdir()
        destination = Path(folder) / "annotation.csv"
        expected = make_dataset(root, count)

        def workload():
            assert write_annotation(root, destination) == count

        # Warm up filesystem caches and verify correctness outside measurements.
        workload()
        verify(root, destination, expected)
        wall_ms, cpu_ms = [], []
        for _ in range(repeats):
            wall_start = time.perf_counter()
            cpu_start = time.process_time()
            workload()
            cpu_ms.append((time.process_time() - cpu_start) * 1000)
            wall_ms.append((time.perf_counter() - wall_start) * 1000)

        # Memory and call profiling are separate runs to avoid mixing overheads.
        tracemalloc.start()
        workload()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        profiler = cProfile.Profile()
        profiler.runcall(workload)
        verify(root, destination, expected)

        print(f"Python: {platform.python_version()} | {platform.system()} {platform.machine()}")
        print(f"Local dataset: {count} PNG files; {len(COLORS)} possible color directories")
        print(f"Timing repetitions: {repeats}")
        print(f"Wall median: {statistics.median(wall_ms):.3f} ms")
        print(f"CPU median: {statistics.median(cpu_ms):.3f} ms")
        print(f"Wall samples (ms): {', '.join(f'{x:.3f}' for x in wall_ms)}")
        print(f"CPU samples (ms): {', '.join(f'{x:.3f}' for x in cpu_ms)}")
        print(f"Peak traced Python allocations: {peak / 1024:.2f} KiB")
        print("CSV verification: PASSED")
        print("\n=== cProfile: cumulative time ===")
        stats = pstats.Stats(profiler).strip_dirs()
        stats.sort_stats("cumulative").print_stats(30)
        print("\n=== cProfile: internal time ===")
        stats.sort_stats("time").print_stats(20)
    print("\n=== cProfile: target path operations ===")
    stats.sort_stats("cumulative").print_stats(r"\((relative_to|resolve)\)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    if not 50 <= args.count <= 1000 or args.repeats < 1:
        parser.error("count must be 50..1000 and repeats must be positive")
    run_benchmark(args.count, args.repeats)

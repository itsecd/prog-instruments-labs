import argparse
import cProfile
import hashlib
import importlib.util
import pstats
import tracemalloc
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

SEED = 17


def load_generator(path: Path):
    spec = importlib.util.spec_from_file_location("matrix_generator", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import generator from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generate_pair(generator, size: int, directory: Path) -> None:
    generator.num.random.seed(SEED)
    first = generator.matrixGenerate(size)
    second = generator.matrixGenerate(size)
    generator.writeMatrix(str(directory / "first.txt"), first, size)
    generator.writeMatrix(str(directory / "second.txt"), second, size)


def peak_write_memory(generator, size: int, destination: Path) -> int:
    generator.num.random.seed(SEED)
    matrix = generator.matrixGenerate(size)
    tracemalloc.start()
    try:
        generator.writeMatrix(str(destination), matrix, size)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--generator", type=Path, default=Path(__file__).with_name("matrixGenerate.py")
    )
    parser.add_argument("--size", type=int, default=1200)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.size < 1 or args.repeat < 1:
        parser.error("--size and --repeat must be positive")

    generator = load_generator(args.generator)
    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        generate_pair(generator, args.size, directory)
        samples = []
        for _ in range(args.repeat):
            start = perf_counter()
            generate_pair(generator, args.size, directory)
            samples.append(perf_counter() - start)
        print(f"Size: {args.size}; repetitions: {args.repeat}; seed: {SEED}")
        print("Samples, seconds:", ", ".join(f"{sample:.4f}" for sample in samples))
        print(f"Median, seconds: {median(samples):.4f}")
        for name in ("first.txt", "second.txt"):
            print(f"SHA-256 {name}: {sha256(directory / name)}")

        profiler = cProfile.Profile()
        profiler.runcall(generate_pair, generator, args.size, directory)
        pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(12)

        peak = peak_write_memory(generator, args.size, directory / "memory.txt")
        print(f"Peak write allocations: {peak:,} bytes")


if __name__ == "__main__":
    main()

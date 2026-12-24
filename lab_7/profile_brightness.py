import cProfile
import hashlib
import pstats
import random
import statistics
import struct
import tempfile
import tracemalloc
from pathlib import Path
from time import perf_counter

from brightness import compute_brightness

SIDE = 2048
IMAGE_COUNT = 8
REPEATS = 4
TRIALS = 5


def create_samples(directory: Path) -> list[Path]:
    random_bytes = random.Random(9)
    header = f"P5\n{SIDE} {SIDE}\n255\n".encode("ascii")
    images = []
    for index in range(IMAGE_COUNT):
        image = directory / f"{index}.pgm"
        image.write_bytes(header + random_bytes.randbytes(SIDE * SIDE))
        images.append(image)
    return images


def measure(images: list[Path]) -> list[float]:
    return [compute_brightness(path) for _ in range(REPEATS) for path in images]


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        images = create_samples(Path(directory))
        values = measure(images)
        digest = hashlib.sha256(struct.pack(f"!{len(values)}d", *values)).hexdigest()

        timings = []
        for _ in range(TRIALS):
            start = perf_counter()
            measure(images)
            timings.append(perf_counter() - start)

        tracemalloc.start()
        try:
            measure(images)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        profile = cProfile.Profile()
        profile.runcall(measure, images)
        print(f"{len(values)} images, {SIDE} x {SIDE} pixels")
        print(f"Result SHA-256: {digest}")
        print(f"Median of {TRIALS} trials: {statistics.median(timings):.4f} s")
        print(f"Peak traced memory: {peak:,} bytes")
        pstats.Stats(profile).strip_dirs().sort_stats("cumulative").print_stats(16)


if __name__ == "__main__":
    main()

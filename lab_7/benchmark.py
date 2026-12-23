"""Reproducible before/after performance benchmark."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from lab_7.algorithms import count_naive, count_optimized


def measure(function, values: list[str]) -> tuple[dict[str, int], float]:
    started = time.perf_counter()
    result = function(values)
    return result, time.perf_counter() - started


def run(items: int, unique: int) -> dict[str, object]:
    randomizer = random.Random(6311)
    values = [f"site-{randomizer.randrange(unique)}" for _ in range(items)]
    before, before_seconds = measure(count_naive, values)
    after, after_seconds = measure(count_optimized, values)
    if before != after:
        raise AssertionError("Implementations produced different results")
    return {
        "items": items,
        "unique_values": unique,
        "before_seconds": before_seconds,
        "after_seconds": after_seconds,
        "speedup": before_seconds / after_seconds if after_seconds else None,
        "results_equal": before == after,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=int, default=30000)
    parser.add_argument("--unique", type=int, default=3000)
    parser.add_argument("--output", type=Path, default=Path("lab_7/benchmark_results.json"))
    args = parser.parse_args()
    if args.items < 1 or args.unique < 1:
        parser.error("--items and --unique must be positive")
    result = run(args.items, args.unique)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

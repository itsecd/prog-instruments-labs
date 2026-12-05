#!/usr/bin/env python3
"""Run the CUDA program for all parameter combinations and save timings."""

import csv
import itertools
import subprocess
import sys
import time

from config import (
    BLOCK_SIZES,
    CSV_HEADER,
    EXECUTION_TIME_MARKER,
    GENERATOR_SCRIPT,
    KERNEL_LOG_NAMES,
    KERNEL_TYPES,
    MATRIX_A_FILE,
    MATRIX_B_FILE,
    MATRIX_SIZES,
    MEDIUM_LINE,
    NUM_RUNS,
    PAUSE_SECONDS,
    PROGRAM_PATH,
    RESULT_FILE,
    RESULTS_FILE,
)


def parse_execution_time(output: str) -> float | None:
    """Find the execution time in the program output, None if it is missing."""
    for line in output.split("\n"):
        if EXECUTION_TIME_MARKER in line:
            return float(line.split(":")[1].strip().split()[0])
    return None


def generate_matrices(size: int) -> None:
    """Create input matrices of the given size with the generator script."""
    subprocess.run([sys.executable, GENERATOR_SCRIPT, str(size)], capture_output=True)


def run_program(block_size: int, kernel_type: int) -> str:
    """Run the CUDA program and return its standard output."""
    command = [
        PROGRAM_PATH,
        MATRIX_A_FILE,
        MATRIX_B_FILE,
        RESULT_FILE,
        str(block_size),
        str(kernel_type),
    ]
    return subprocess.run(command, capture_output=True, text=True).stdout


def run_experiment(size: int, block_size: int, kernel_type: int) -> float | None:
    """Run one experiment and return its execution time in seconds."""
    kernel_name = KERNEL_LOG_NAMES[kernel_type]
    print(
        f"  N={size}, block={block_size}, kernel={kernel_name}...",
        end=" ",
        flush=True,
    )

    generate_matrices(size)
    exec_time = parse_execution_time(run_program(block_size, kernel_type))

    if exec_time is None:
        print("ERROR")
    else:
        print(f"time={exec_time} sec")
    return exec_time


def main() -> None:
    """Run all experiments and write the results to a CSV file."""
    print("=" * MEDIUM_LINE)
    print("CUDA Matrix Multiplication Experiments - Lab4")
    print("=" * MEDIUM_LINE)

    combinations = list(itertools.product(MATRIX_SIZES, BLOCK_SIZES, KERNEL_TYPES))
    total = len(combinations) * NUM_RUNS
    print(f"Total experiments: {total}")

    with open(RESULTS_FILE, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_HEADER)

        current = 0
        for size, block_size, kernel_type in combinations:
            kernel_name = KERNEL_LOG_NAMES[kernel_type]
            for run_num in range(1, NUM_RUNS + 1):
                current += 1
                print(
                    f"\n[{size}x{size}, block={block_size}, kernel={kernel_name}, "
                    f"run={run_num}] ({current}/{total})"
                )
                exec_time = run_experiment(size, block_size, kernel_type)
                if exec_time is not None:
                    writer.writerow([size, block_size, kernel_type, run_num, exec_time])
                time.sleep(PAUSE_SECONDS)

    print(f"\nResults saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()

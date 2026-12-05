#!/usr/bin/env python3
"""Run the CUDA program for all parameter combinations and save timings."""

import csv
import itertools
import logging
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
    LOG_TEXT_PREVIEW,
    MATRIX_A_FILE,
    MATRIX_B_FILE,
    MATRIX_SIZES,
    NUM_RUNS,
    PAUSE_SECONDS,
    PROGRAM_PATH,
    RESULT_FILE,
    RESULTS_FILE,
)
from logging_config import get_logger, log_event, setup_logging

logger = get_logger("run_experiments")


def parse_execution_time(output: str) -> float | None:
    """Find the execution time in the program output, None if it is missing."""
    for line in output.split("\n"):
        if EXECUTION_TIME_MARKER in line:
            try:
                return float(line.split(":")[1].strip().split()[0])
            except (IndexError, ValueError):
                log_event(
                    logger,
                    logging.WARNING,
                    "TIME_PARSE_FAILED",
                    line=line[:LOG_TEXT_PREVIEW],
                )
                return None
    return None


def generate_matrices(size: int) -> None:
    """Create input matrices of the given size with the generator script."""
    result = subprocess.run(
        [sys.executable, GENERATOR_SCRIPT, str(size)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        log_event(
            logger,
            logging.WARNING,
            "GENERATOR_FAILED",
            size=size,
            returncode=result.returncode,
            stderr=result.stderr[:LOG_TEXT_PREVIEW],
        )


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
    try:
        completed = subprocess.run(command, capture_output=True, text=True)
    except FileNotFoundError:
        log_event(logger, logging.ERROR, "PROGRAM_NOT_FOUND", path=PROGRAM_PATH)
        raise
    if completed.returncode != 0:
        log_event(
            logger,
            logging.WARNING,
            "PROGRAM_FAILED",
            block_size=block_size,
            kernel=KERNEL_LOG_NAMES[kernel_type],
            returncode=completed.returncode,
            stderr=completed.stderr[:LOG_TEXT_PREVIEW],
        )
    return completed.stdout


def run_experiment(size: int, block_size: int, kernel_type: int) -> float | None:
    """Run one experiment on the current input matrices, return its time in seconds.

    The matrices of the given size must already be generated: the CUDA program
    only reads them, so one pair can be used by all runs of the same size.
    """
    kernel_name = KERNEL_LOG_NAMES[kernel_type]
    context = {"size": size, "block_size": block_size, "kernel": kernel_name}
    log_event(logger, logging.DEBUG, "EXPERIMENT_STARTED", **context)

    exec_time = parse_execution_time(run_program(block_size, kernel_type))

    if exec_time is None:
        log_event(logger, logging.ERROR, "EXECUTION_TIME_MISSING", **context)
    else:
        log_event(
            logger, logging.INFO, "EXPERIMENT_FINISHED", seconds=exec_time, **context
        )
    return exec_time


def main() -> None:
    """Run all experiments and write the results to a CSV file."""
    log_event(logger, logging.INFO, "APP_STARTED", script="run_experiments")

    combinations = list(itertools.product(MATRIX_SIZES, BLOCK_SIZES, KERNEL_TYPES))
    total = len(combinations) * NUM_RUNS
    log_event(
        logger,
        logging.INFO,
        "EXPERIMENTS_PLANNED",
        total=total,
        sizes=MATRIX_SIZES,
        block_sizes=BLOCK_SIZES,
        runs=NUM_RUNS,
    )

    saved = failed = current = 0
    generated_size = None
    with open(RESULTS_FILE, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_HEADER)

        for size, block_size, kernel_type in combinations:
            if size != generated_size:
                generate_matrices(size)
                generated_size = size
            for run_num in range(1, NUM_RUNS + 1):
                current += 1
                log_event(
                    logger,
                    logging.DEBUG,
                    "RUN_STARTED",
                    run=run_num,
                    progress=f"{current}/{total}",
                )
                exec_time = run_experiment(size, block_size, kernel_type)
                if exec_time is None:
                    failed += 1
                else:
                    saved += 1
                    writer.writerow([size, block_size, kernel_type, run_num, exec_time])
                time.sleep(PAUSE_SECONDS)

    level = logging.WARNING if failed else logging.INFO
    log_event(
        logger, level, "RESULTS_SAVED", file=RESULTS_FILE, saved=saved, failed=failed
    )


if __name__ == "__main__":
    setup_logging()
    main()

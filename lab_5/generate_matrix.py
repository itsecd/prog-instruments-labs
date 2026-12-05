"""Generate two random float32 matrices and save them to text files."""

import logging
import sys

import numpy as np

from config import MATRIX_A_FILE, MATRIX_B_FILE
from logging_config import get_logger, log_event, setup_logging
from matrix_io import write_matrix

logger = get_logger("generate_matrix")


def generate_matrices(size: int) -> None:
    """Create random matrices A and B of the given size."""
    write_matrix(MATRIX_A_FILE, np.random.rand(size, size).astype(np.float32))
    write_matrix(MATRIX_B_FILE, np.random.rand(size, size).astype(np.float32))
    log_event(
        logger,
        logging.INFO,
        "MATRICES_GENERATED",
        size=size,
        files=[MATRIX_A_FILE, MATRIX_B_FILE],
    )


def main(argv: list[str]) -> int:
    """Run the generator, return the exit code."""
    log_event(
        logger, logging.DEBUG, "APP_STARTED", script="generate_matrix", args=argv[1:]
    )
    if len(argv) != 2:
        log_event(
            logger, logging.WARNING, "INVALID_ARGUMENTS", expected=1, got=len(argv) - 1
        )
        print("Usage: python generate_matrix.py N")
        return 1
    size = int(argv[1])
    generate_matrices(size)
    print(f"Matrices generated for N={size}")
    return 0


if __name__ == "__main__":
    setup_logging()
    sys.exit(main(sys.argv))

"""Check that the result of the CUDA program equals A * B."""

import logging
import sys

import numpy as np

from config import VERIFY_ATOL
from logging_config import get_logger, log_event, setup_logging
from matrix_io import read_matrix

logger = get_logger("verify")


def is_correct(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    """Compare the computed matrix with numpy's product."""
    expected = np.dot(a, b)
    if c.shape != expected.shape:
        log_event(
            logger,
            logging.ERROR,
            "VERIFY_SHAPE_MISMATCH",
            result_shape=list(c.shape),
            expected_shape=list(expected.shape),
        )
        raise ValueError("result shape differs from the shape of A * B")
    return bool(np.allclose(c, expected, atol=VERIFY_ATOL))


def main(argv: list[str]) -> int:
    """Run the verification, return the exit code."""
    log_event(logger, logging.DEBUG, "APP_STARTED", script="verify", args=argv[1:])
    if len(argv) != 4:
        log_event(
            logger, logging.WARNING, "INVALID_ARGUMENTS", expected=3, got=len(argv) - 1
        )
        print("Usage: python verify.py matrixA.txt matrixB.txt result.txt")
        return 1
    a, b, c = (read_matrix(path) for path in argv[1:4])
    if is_correct(a, b, c):
        log_event(logger, logging.INFO, "VERIFY_PASSED", size=a.shape[0])
        print("✓ Verification passed!")
    else:
        max_diff = float(np.max(np.abs(c - np.dot(a, b))))
        log_event(
            logger,
            logging.ERROR,
            "VERIFY_FAILED",
            size=a.shape[0],
            max_difference=max_diff,
            tolerance=VERIFY_ATOL,
        )
        print("✗ Verification failed!")
        print(f"Max difference: {max_diff}")
    return 0


if __name__ == "__main__":
    setup_logging()
    sys.exit(main(sys.argv))

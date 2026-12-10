"""Reading and writing of matrices in the text format used by the CUDA program.

The first line of a file holds the matrix size, the following lines hold rows.
"""

import logging
from pathlib import Path

import numpy as np

from config import MATRIX_FLOAT_FORMAT, MATRIX_HEADER_ROWS
from logging_config import get_logger, log_event

logger = get_logger("matrix_io")


def write_matrix(path: str | Path, matrix: np.ndarray) -> None:
    """Write a square matrix preceded by its size."""
    with open(path, "w") as file:
        file.write(f"{matrix.shape[0]}\n")
        np.savetxt(file, matrix, fmt=MATRIX_FLOAT_FORMAT)
    log_event(
        logger, logging.DEBUG, "MATRIX_WRITTEN", path=str(path), size=matrix.shape[0]
    )


def read_matrix(path: str | Path) -> np.ndarray:
    """Read a matrix written by write_matrix or by the CUDA program."""
    try:
        matrix = np.loadtxt(path, skiprows=MATRIX_HEADER_ROWS)
    except (OSError, ValueError) as error:
        log_event(
            logger,
            logging.ERROR,
            "MATRIX_READ_FAILED",
            path=str(path),
            error=f"{type(error).__name__}: {error}",
        )
        raise
    log_event(
        logger, logging.DEBUG, "MATRIX_READ", path=str(path), shape=list(matrix.shape)
    )
    return matrix

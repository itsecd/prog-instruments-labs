"""Reading and writing of matrices in the text format used by the CUDA program.

The first line of a file holds the matrix size, the following lines hold rows.
"""

from pathlib import Path

import numpy as np

from config import MATRIX_FLOAT_FORMAT, MATRIX_HEADER_ROWS


def write_matrix(path: str | Path, matrix: np.ndarray) -> None:
    """Write a square matrix preceded by its size."""
    with open(path, "w") as file:
        file.write(f"{matrix.shape[0]}\n")
        np.savetxt(file, matrix, fmt=MATRIX_FLOAT_FORMAT)


def read_matrix(path: str | Path) -> np.ndarray:
    """Read a matrix written by write_matrix or by the CUDA program."""
    return np.loadtxt(path, skiprows=MATRIX_HEADER_ROWS)

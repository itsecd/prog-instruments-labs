"""Generate two random float32 matrices and save them to text files."""

import sys

import numpy as np

from config import MATRIX_A_FILE, MATRIX_B_FILE
from matrix_io import write_matrix


def generate_matrices(size: int) -> None:
    """Create random matrices A and B of the given size."""
    write_matrix(MATRIX_A_FILE, np.random.rand(size, size).astype(np.float32))
    write_matrix(MATRIX_B_FILE, np.random.rand(size, size).astype(np.float32))


def main(argv: list[str]) -> int:
    """Run the generator, return the exit code."""
    if len(argv) != 2:
        print("Usage: python generate_matrix.py N")
        return 1
    size = int(argv[1])
    generate_matrices(size)
    print(f"Matrices generated for N={size}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

"""Check that the result of the CUDA program equals A * B."""

import sys

import numpy as np

from config import VERIFY_ATOL
from matrix_io import read_matrix


def is_correct(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    """Compare the computed matrix with numpy's product."""
    return bool(np.allclose(c, np.dot(a, b), atol=VERIFY_ATOL))


def main(argv: list[str]) -> int:
    """Run the verification, return the exit code."""
    if len(argv) != 4:
        print("Usage: python verify.py matrixA.txt matrixB.txt result.txt")
        return 1
    a, b, c = (read_matrix(path) for path in argv[1:4])
    if is_correct(a, b, c):
        print("✓ Verification passed!")
    else:
        print("✗ Verification failed!")
        print(f"Max difference: {np.max(np.abs(c - np.dot(a, b)))}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

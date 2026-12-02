import argparse
import logging

import numpy as np
from numpy.typing import NDArray

if __package__:
    from .logging_config import add_logging_options, configure_logging
else:
    from logging_config import add_logging_options, configure_logging

logger = logging.getLogger("matrix_tools.generate")


def writeMatrix(filePath: str, matrix: NDArray[np.int_], size: int) -> None:
    with open(filePath, "w", encoding="utf-8") as file:
        file.write(f"{size}\n")
        file.write("\n".join(" ".join(map(str, row)) for row in matrix))

    logger.info("Wrote %s matrix to %s", matrix.shape, filePath)


def matrixGenerate(size: int) -> NDArray[np.int_]:
    matrix = np.random.randint(-1000, 1000, (size, size))
    logger.debug(
        "Generated random matrix shape=%s dtype=%s", matrix.shape, matrix.dtype
    )
    return matrix


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-s", "--size", type=int, default=2000, help="Size of each matrix"
    )
    parser.add_argument(
        "-m1", "--matrix1-file", default="matrix1.txt", help="First output file"
    )
    parser.add_argument(
        "-m2", "--matrix2-file", default="matrix2.txt", help="Second output file"
    )
    add_logging_options(parser)
    args = parser.parse_args()
    try:
        configure_logging(args.log_level, args.log_file)
    except OSError as error:
        parser.error(str(error))

    logger.info(
        "Generating two matrices size=%s outputs=%s, %s",
        args.size,
        args.matrix1_file,
        args.matrix2_file,
    )
    try:
        first = matrixGenerate(args.size)
        second = matrixGenerate(args.size)
        writeMatrix(args.matrix1_file, first, args.size)
        writeMatrix(args.matrix2_file, second, args.size)
    except (OSError, ValueError):
        logger.exception(
            "Matrix generation failed size=%s outputs=%s, %s",
            args.size,
            args.matrix1_file,
            args.matrix2_file,
        )


if __name__ == "__main__":
    main()

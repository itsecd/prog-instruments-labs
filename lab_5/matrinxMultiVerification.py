import argparse
import logging

import numpy as np
from numpy.typing import NDArray

if __package__:
    from .logging_config import add_logging_options, configure_logging
else:
    from logging_config import add_logging_options, configure_logging

logger = logging.getLogger("matrix_tools.verify")


def readMatrixFromFile(filePath: str) -> NDArray[np.generic]:
    logger.debug("Reading matrix from %s", filePath)
    with open(filePath, encoding="utf-8") as file:
        size = int(file.readline())
        rows = [list(map(int, file.readline().split())) for _ in range(size)]

    matrix = np.array(rows)
    logger.debug(
        "Read matrix path=%s declared_size=%s shape=%s", filePath, size, matrix.shape
    )
    return matrix


def main() -> None:
    parser = argparse.ArgumentParser()
    add_logging_options(parser)
    args = parser.parse_args()
    try:
        configure_logging(args.log_level, args.log_file)
    except OSError as error:
        parser.error(str(error))

    paths = ("matrix1.txt", "matrix2.txt", "matrixResult.txt")
    logger.info("Verifying matrix product inputs=%s, %s result=%s", *paths)
    try:
        first, second, expected = (readMatrixFromFile(path) for path in paths)
        product = np.dot(first, second)
        if np.array_equal(product, expected):
            logger.info("Matrix product matches %s shape=%s", paths[2], product.shape)
        else:
            logger.warning(
                "Matrix product differs from %s calculated_shape=%s expected_shape=%s",
                paths[2],
                product.shape,
                expected.shape,
            )
    except (OSError, ValueError, OverflowError):
        logger.exception("Matrix verification failed inputs=%s, %s result=%s", *paths)


if __name__ == "__main__":
    main()

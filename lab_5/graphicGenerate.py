import argparse
import logging

import matplotlib.pyplot as plt

if __package__:
    from .logging_config import add_logging_options, configure_logging
else:
    from logging_config import add_logging_options, configure_logging

logger = logging.getLogger("matrix_tools.plot")


def createAndSaveGraphic(
    filePath: str, dataMatrixSizes: list[int], dataMatrixTimes: list[float]
) -> None:
    logger.info(
        "Rendering timing chart points=%s output=%s", len(dataMatrixSizes), filePath
    )
    figure, axes = plt.subplots(figsize=(10, 5))
    try:
        axes.plot(dataMatrixSizes, dataMatrixTimes, marker="o", color="green")
        axes.set(
            title=(
                "Graphic of the dependence of the execution time "
                "of matrix multiplication"
            ),
            xlabel="Matrixs size (N x N)",
            ylabel="Time execution (seconds)",
        )
        axes.axhline(0, color="black", linewidth=0.9, linestyle="--")
        axes.axvline(0, color="black", linewidth=0.9, linestyle="--")
        axes.grid(color="gray", linestyle="--", linewidth=0.3)

        figure.savefig(filePath, dpi=300)
        logger.info("Saved timing chart to %s", filePath)
        plt.show()
    finally:
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    add_logging_options(parser)
    args = parser.parse_args()
    try:
        configure_logging(args.log_level, args.log_file)
    except OSError as error:
        parser.error(str(error))

    sizes = [0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000]
    times = [
        0,
        0.072296,
        0.585832,
        1.973700,
        4.642923,
        9.177902,
        16.099580,
        27.256850,
        39.934981,
    ]
    file_path = "matrixMultiplicationResult.png"
    try:
        createAndSaveGraphic(file_path, sizes, times)
    except (OSError, ValueError, RuntimeError):
        logger.exception("Could not create timing chart output=%s", file_path)


if __name__ == "__main__":
    main()

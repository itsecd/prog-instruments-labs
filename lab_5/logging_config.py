import argparse
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def add_logging_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--log-level", choices=LEVELS, default="INFO")
    parser.add_argument("--log-file", type=Path)


def configure_logging(level: str, file_path: Path | None) -> None:
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)-8s %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if file_path is not None:
        handlers.append(
            RotatingFileHandler(
                file_path, maxBytes=1_048_576, backupCount=2, encoding="utf-8"
            )
        )

    logger = logging.getLogger("matrix_tools")
    for previous in logger.handlers[:]:
        logger.removeHandler(previous)
        previous.close()

    logger.setLevel(level)
    logger.propagate = False
    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)

"""Configure logging for the command-line application."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


APP_LOGGER = "catalog_parser"
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def configure_logging(level: str, log_file: Path) -> None:
    """Send application records to stderr and a rotating UTF-8 file."""
    logger = logging.getLogger(APP_LOGGER)
    formatter = logging.Formatter(LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")

    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        log_file, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    console_handler = logging.StreamHandler()
    for handler in (console_handler, file_handler):
        handler.setLevel(level)
        handler.setFormatter(formatter)

    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(level)
    logger.propagate = False
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

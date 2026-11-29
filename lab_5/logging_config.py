"""Logging configuration for Expense Tracker."""

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent / "logs"

LOG_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(message)s"
)


def setup_logging() -> logging.Logger:
    """Configure console and rotating file logging."""
    logger = logging.getLogger("expense_tracker")

    if logger.handlers:
        return logger

    level_name = os.getenv(
        "EXPENSE_TRACKER_LOG_LEVEL", "INFO"
    ).upper()

    valid_levels = {
        "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
    }

    if level_name not in valid_levels:
        raise ValueError(f"Invalid log level: {level_name}")

    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    formatter = logging.Formatter(LOG_FORMAT)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(
        getattr(logging, level_name)
    )
    console_handler.setFormatter(formatter)

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    file_handler = RotatingFileHandler(
        LOG_DIR / "expense_tracker.log",
        maxBytes=1_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger

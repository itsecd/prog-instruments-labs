"""Centralized Loguru configuration for the image viewer application."""

import os
import sys
from pathlib import Path

from loguru import logger

LOG_PATH = Path(__file__).with_name("viewer.log")
VALID_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

LOG_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{extra[component]: <9}</cyan> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
    "<level>{message}</level>"
)

FILE_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
    "{level: <8} | "
    "{extra[component]: <9} | "
    "{name}:{function}:{line} | pid={process} - "
    "{message}"
)


def configure_logging() -> None:
    """Configure console and rotating file sinks for Loguru."""
    requested_level = os.getenv("VIEWER_LOG_LEVEL", "INFO").upper()
    console_level = requested_level if requested_level in VALID_LEVELS else "INFO"

    logger.remove()
    logger.configure(extra={"component": "app"})

    logger.add(
        sys.stderr,
        level=console_level,
        format=LOG_FORMAT,
        colorize=True,
    )

    try:
        logger.add(
            LOG_PATH,
            level="DEBUG",
            format=FILE_FORMAT,
            encoding="utf-8",
            rotation="5 MB",
            retention="7 days",
            compression="zip",
            backtrace=True,
            diagnose=False,
        )
    except OSError as exc:
        logger.warning(
            "Could not initialize log file handler at '{}': {}",
            LOG_PATH,
            exc,
        )

    if requested_level not in VALID_LEVELS:
        logger.warning(
            "Invalid VIEWER_LOG_LEVEL='{}', falling back to '{}'",
            requested_level,
            console_level,
        )
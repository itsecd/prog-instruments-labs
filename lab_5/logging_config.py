"""Настройка журнала консольного приложения."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def configure_logging() -> None:
    """Настраивает консоль и журнал в рабочем каталоге процесса."""
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console.setFormatter(formatter)
    logging.basicConfig(level=logging.DEBUG, handlers=[console], force=True)

    directory = Path("logs")
    directory.mkdir(exist_ok=True)
    journal = RotatingFileHandler(
        directory / "app.log", maxBytes=1024 * 1024, backupCount=3, encoding="utf-8"
    )
    journal.setLevel(logging.DEBUG)
    journal.setFormatter(formatter)
    logging.getLogger().addHandler(journal)

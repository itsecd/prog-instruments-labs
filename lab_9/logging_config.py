"""Настройка журнала консольного приложения."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path


def configure_logging(cfg: dict) -> None:
    """Настраивает консоль и журнал в рабочем каталоге процесса."""
    console = logging.StreamHandler()
    console.setLevel(cfg["log_level"])
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console.setFormatter(formatter)
    logging.basicConfig(level=cfg["log_level"], handlers=[console], force=True)

    path = Path(cfg["log_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    journal = RotatingFileHandler(
        path,
        maxBytes=cfg["log_max_bytes"],
        backupCount=cfg["log_backups"],
        encoding="utf-8",
    )
    journal.setLevel(cfg["log_level"])
    journal.setFormatter(formatter)
    logging.getLogger().addHandler(journal)


@contextmanager
def file_operation(
    logger: logging.Logger, role: str, *, output: str | None = None
) -> Iterator[None]:
    """Регистрирует операции с файлами, не раскрывая пути и содержимое."""
    writing = output is not None
    if output is not None and Path(output).is_file():
        logger.warning("Будет перезаписан файл (%s)", role)
    try:
        yield
    except OSError as exc:
        action = "записи" if writing else "чтения"
        logger.error("Ошибка %s файла (%s) — %s", action, role, type(exc).__name__)
        raise
    logger.debug("Файл %s (%s)", "сохранён" if writing else "загружен", role)

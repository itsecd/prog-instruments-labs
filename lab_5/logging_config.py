"""Настройка журнала консольного приложения."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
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

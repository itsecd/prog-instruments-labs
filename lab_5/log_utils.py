import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def create_file_handler(path: Path, level: int) -> RotatingFileHandler:
    """Создание обработчика для записи логов в файл."""
    handler = RotatingFileHandler(
        path, maxBytes=1024 * 1024, backupCount=3, encoding="utf-8", delay=True
    )
    handler.setLevel(level)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(funcName)s | %(message)s")
    )
    return handler


def setup_logger(log_dir: str | Path) -> logging.Logger:
    """Настройка вывода сообщений в консоль и файлы."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("forms")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    for handler in logger.handlers.copy():
        logger.removeHandler(handler)
        handler.close()

    console = logging.StreamHandler()
    console.setLevel(logging.WARNING)
    console.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))

    logger.addHandler(console)
    logger.addHandler(create_file_handler(log_dir / "app.log", logging.DEBUG))
    logger.addHandler(create_file_handler(log_dir / "errors.log", logging.ERROR))
    return logger

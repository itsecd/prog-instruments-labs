import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def setup_logger(name: str = "calculator") -> logging.Logger:
    """Настраивает логгер с выводом в консоль и файл с ротацией."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)-8s %(name)s:%(funcName)s:%(lineno)d %(message)s"
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    log_path = Path(__file__).parent / "logs" / "app.log"
    log_path.parent.mkdir(exist_ok=True)
    file_handler = RotatingFileHandler(
        log_path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger
"""Конфигурация логирования приложения Songxter."""

import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d | %(message)s"
)
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


class SensitiveDataFilter(logging.Filter):
    """Маскирует токены и ключи авторизации в сообщениях лога."""

    TOKEN_PATTERN = re.compile(
        r"(token[=:]\s*Bearer\s+|Bearer\s+|token[=:]\s*(?!Bearer\s))([A-Za-z0-9._-]+)",
        re.IGNORECASE,
    )

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        masked = self.TOKEN_PATTERN.sub(r"\1***REDACTED***", message)
        if masked != message:
            record.msg = masked
            record.args = ()
        return True


def setup_logging(
    log_file: Path = Path("lab_5/songxter_sync.log"),
    level: int = logging.DEBUG,
) -> logging.Logger:
    """Настраивает корневой логгер сервиса с выводом в консоль и ротируемый файл."""
    logger = logging.getLogger("songxter")
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        logger.handlers.clear()

    log_file.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)
    security_filter = SensitiveDataFilter()

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(security_filter)

    file_handler = RotatingFileHandler(
        filename=log_file,
        maxBytes=1_048_576,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(security_filter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger

"""Logging configuration shared by all scripts of the experiments.

Every record is one line with tab separated fields:
UTC time, level, application, host, logger name, event code and JSON data.
"""

import json
import logging
import logging.handlers
import socket
import time
from pathlib import Path

from config import APP_NAME, LOG_BACKUP_COUNT, LOG_FILE, LOG_MAX_BYTES

LOG_FORMAT = "%(asctime)s\t%(levelname)s\t%(app)s\t%(host)s\t%(name)s\t%(message)s"


class UtcFormatter(logging.Formatter):
    """Formatter that writes the time in UTC with milliseconds."""

    converter = time.gmtime

    def formatTime(  # noqa: N802
        self, record: logging.LogRecord, datefmt: str | None = None
    ) -> str:
        """Return an ISO 8601 time like 2026-12-05T10:15:30.123Z."""
        moment = time.strftime("%Y-%m-%dT%H:%M:%S", self.converter(record.created))
        return f"{moment}.{int(record.msecs):03d}Z"


class ContextFilter(logging.Filter):
    """Add the application name and the host name to every record."""

    def __init__(self) -> None:
        super().__init__()
        self.host = socket.gethostname()

    def filter(self, record: logging.LogRecord) -> bool:
        record.app = APP_NAME
        record.host = self.host
        return True


def get_logger(name: str) -> logging.Logger:
    """Return a logger that belongs to the application namespace."""
    return logging.getLogger(f"{APP_NAME}.{name}")


def log_event(logger: logging.Logger, level: int, event: str, **fields: object) -> None:
    """Write an event code followed by its data as JSON."""
    data = json.dumps(fields, ensure_ascii=False, sort_keys=True, default=str)
    logger.log(level, "%s\t%s", event, data)


def setup_logging(
    console_level: int = logging.INFO,
    log_file: Path | None = LOG_FILE,
) -> logging.Logger:
    """Configure the application logger: rotating file and console output.

    The file receives all records starting from DEBUG, the console only
    records of console_level and above. Calling the function again replaces
    the handlers, so records are never duplicated.
    """
    logger = logging.getLogger(APP_NAME)
    logger.setLevel(logging.DEBUG)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = UtcFormatter(LOG_FORMAT)
    context = ContextFilter()

    console = logging.StreamHandler()
    console.setLevel(console_level)
    handlers: list[logging.Handler] = [console]

    file_error = None
    if log_file is not None:
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.handlers.RotatingFileHandler(
                log_file,
                maxBytes=LOG_MAX_BYTES,
                backupCount=LOG_BACKUP_COUNT,
                encoding="utf-8",
            )
            file_handler.setLevel(logging.DEBUG)
            handlers.append(file_handler)
        except OSError as error:
            file_error = error

    for handler in handlers:
        handler.setFormatter(formatter)
        handler.addFilter(context)
        logger.addHandler(handler)

    if file_error is not None:
        log_event(
            logger,
            logging.WARNING,
            "LOG_FILE_UNAVAILABLE",
            path=str(log_file),
            error=str(file_error),
        )
    return logger

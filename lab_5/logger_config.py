import logging
import logging.config
from pathlib import Path

DEFAULT_LOG_FILE = "logs/hybrid_crypto.log"
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

CONSOLE_FORMAT = "%(levelname)-8s %(message)s"
FILE_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d"
    " | %(message)s"
)
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

MAX_LOG_BYTES = 1_000_000
BACKUP_COUNT = 3


def setup_logging(
    console_level: str = "INFO", log_file: str = DEFAULT_LOG_FILE
) -> None:
    """
    Настраивает логирование всего приложения.

    В консоль пишутся сообщения начиная с console_level в коротком виде.
    В файл пишется всё начиная с DEBUG с датой, модулем и номером строки.
    Файл ротируется по размеру, хранятся BACKUP_COUNT старых копий.

    :param console_level: минимальный уровень сообщений для консоли
    :param log_file: путь к файлу журнала
    :return: None
    """
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "console": {"format": CONSOLE_FORMAT},
                "file": {"format": FILE_FORMAT, "datefmt": DATE_FORMAT},
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "level": console_level,
                    "formatter": "console",
                    "stream": "ext://sys.stdout",
                },
                "file": {
                    "class": "logging.handlers.RotatingFileHandler",
                    "level": "DEBUG",
                    "formatter": "file",
                    "filename": log_file,
                    "maxBytes": MAX_LOG_BYTES,
                    "backupCount": BACKUP_COUNT,
                    "encoding": "utf-8",
                },
            },
            "root": {"level": "DEBUG", "handlers": ["console", "file"]},
        }
    )
    # Предупреждения библиотек (warnings.warn) тоже попадают в журнал.
    logging.captureWarnings(True)
    logging.getLogger(__name__).debug(
        "Логирование настроено: консоль=%s, файл=%s", console_level, log_file
    )

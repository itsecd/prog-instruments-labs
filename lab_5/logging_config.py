import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)


def setup_logging(level: int = logging.INFO) -> None:
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s (%(funcName)s): %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    formatter.default_msec_format = "%s,%03d"

    root = logging.getLogger()
    root.setLevel(level)

    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(formatter)

    app_file = RotatingFileHandler(
        LOG_DIR / "app.log", maxBytes=1024 * 1024, backupCount=5, encoding="utf-8"
    )
    app_file.setLevel(level)
    app_file.setFormatter(formatter)

    error_file = RotatingFileHandler(
        LOG_DIR / "error.log", maxBytes=1024 * 1024, backupCount=5, encoding="utf-8"
    )
    error_file.setLevel(logging.ERROR)
    error_file.setFormatter(formatter)

    root.addHandler(console)
    root.addHandler(app_file)
    root.addHandler(error_file)
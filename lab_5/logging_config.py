import json
import logging
import logging.config
import time
from pathlib import Path


class UTCFormatter(logging.Formatter):
    """
    Форматировщик записей с использованием времени UTC
    """

    converter = time.gmtime


def setup_logging() -> None:
    """
    Настраивает систему логирования на основе JSON-файла
    """
    base_dir = Path(__file__).resolve().parent

    logs_dir = base_dir / "logs"
    logs_dir.mkdir(exist_ok=True)

    config_path = base_dir / "logging_config.json"

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    for handler in config["handlers"].values():
        if "filename" in handler:
            handler["filename"] = str(base_dir / handler["filename"])

    logging.config.dictConfig(config)
"""Запуск диагностики связи несколько раз подряд (с логированием)."""

import logging

from telemetry import TelemetryDiagnostics

ATTEMPTS = 5
LOG_FILE = "telemetry.log"

logger = logging.getLogger(__name__)


def setup_logging():
    """Настраивает логирование: INFO и выше в консоль, DEBUG и выше в файл."""
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(funcName)s | %(message)s"
    )
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    root.addHandler(console_handler)
    root.addHandler(file_handler)


def run_check(diagnostics):
    """Запускает одну проверку связи и возвращает True, если она удалась."""
    try:
        diagnostics.check_transmission()
    except Exception:
        logger.warning("Transmission check did not pass")
        return False
    logger.info("Transmission check passed")
    return True


def main():
    """Выполняет несколько проверок и выводит итог."""
    setup_logging()
    logger.info("Application started")
    diagnostics = TelemetryDiagnostics()
    passed = 0
    for number in range(1, ATTEMPTS + 1):
        logger.info("Starting check %d of %d", number, ATTEMPTS)
        if run_check(diagnostics):
            passed += 1
    logger.info("Passed %d of %d checks", passed, ATTEMPTS)


if __name__ == "__main__":
    main()

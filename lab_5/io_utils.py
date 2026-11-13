import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def load_json(file_path: str) -> dict:
    """
    Читает JSON-файл.

    :param file_path: путь к JSON-файлу
    :return: данные из JSON-файла
    """
    logger.debug("Чтение JSON-файла %s", file_path)
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)
    except FileNotFoundError as error:
        logger.error("JSON-файл не найден: %s", file_path)
        raise FileNotFoundError(f"Файл не найден: {file_path}") from error
    except json.JSONDecodeError as error:
        logger.error(
            "Некорректный JSON в %s: строка %d, столбец %d",
            file_path,
            error.lineno,
            error.colno,
        )
        raise ValueError(f"Ошибка чтения JSON-файла: {file_path}") from error

    logger.debug("Из %s прочитаны ключи: %s", file_path, sorted(data))
    return data


def dump_json(file_path: str, data: dict) -> None:
    """
    Записывает словарь в JSON-файл.

    :param file_path: путь к JSON-файлу
    :param data: данные для записи
    :return: None
    """
    logger.debug("Запись JSON-файла %s", file_path)
    try:
        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4, ensure_ascii=False)
    except OSError as error:
        logger.error("Не удалось записать JSON-файл %s: %s", file_path, error)
        raise OSError(f"Ошибка записи JSON-файла: {file_path}") from error


def load_blob(file_path: str) -> bytes:
    """
    Читает бинарный файл.

    :param file_path: путь к файлу
    :return: данные из файла
    """
    try:
        with open(file_path, "rb") as file:
            data = file.read()
    except FileNotFoundError as error:
        logger.error("Файл не найден: %s", file_path)
        raise FileNotFoundError(f"Файл не найден: {file_path}") from error

    logger.debug("Прочитано %d байт из %s", len(data), file_path)
    return data


def dump_blob(file_path: str, data: bytes) -> None:
    """
    Записывает данные в бинарный файл.

    :param file_path: путь к файлу
    :param data: данные для записи
    :return: None
    """
    try:
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "wb") as file:
            file.write(data)
    except OSError as error:
        logger.error("Не удалось записать файл %s: %s", file_path, error)
        raise OSError(f"Ошибка записи файла: {file_path}") from error

    logger.debug("Записано %d байт в %s", len(data), file_path)

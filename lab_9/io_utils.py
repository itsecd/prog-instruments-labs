"""Чтение и запись бинарных файлов."""

from pathlib import Path

from errors import FileWriteError, MissingFileError


def load_blob(file_path: str) -> bytes:
    """
    Читает бинарный файл.

    :param file_path: путь к файлу
    :return: данные из файла
    """
    try:
        with Path(file_path).open("rb") as file:
            return file.read()
    except FileNotFoundError as error:
        raise MissingFileError(file_path) from error


def dump_blob(file_path: str, data: bytes) -> None:
    """
    Записывает данные в бинарный файл.

    :param file_path: путь к файлу
    :param data: данные для записи
    :return: None
    """
    try:
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        with Path(file_path).open("wb") as file:
            file.write(data)
    except OSError as error:
        raise FileWriteError(file_path) from error

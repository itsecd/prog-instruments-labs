"""Чтение и запись файлов."""

from pathlib import Path

from constants import ENCODING


def read_file(file_path: Path) -> str:
    """Чтение содержимого файла.

    Args:
        file_path: Путь к файлу для чтения

    Returns:
        Содержимое файла в виде строки

    Raises:
        FileNotFoundError: Если файл не найден
        OSError: При ошибках чтения файла
    """
    try:
        return file_path.read_text(encoding=ENCODING)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Файл {file_path} не найден") from error
    except (OSError, UnicodeDecodeError) as error:
        raise OSError(f"Ошибка при чтении файла {file_path}: {error}") from error


def save_to_file(file_path: Path, content: str) -> None:
    """Сохранение содержимого в файл.

    Args:
        file_path: Путь к файлу для сохранения
        content: Содержимое для сохранения
    """
    file_path.write_text(content, encoding=ENCODING)

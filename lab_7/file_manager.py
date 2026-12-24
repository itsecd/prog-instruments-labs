"""
Модуль работы с файлами.
"""

import json
from pathlib import Path
from functools import lru_cache


class FileManager:
    """Чтение, запись файлов и работа с JSON."""

    @staticmethod
    def read(path: str) -> bytes:
        file_path = Path(path)

        if not file_path.exists():
            raise FileNotFoundError(f"Файл не найден: {path}")

        try:
            with open(file_path, "rb") as file:
                return file.read()
        except Exception as exc:
            raise RuntimeError(f"Ошибка чтения файла: {exc}") from exc

    @staticmethod
    def write(path: str, data: bytes) -> None:
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)

            with open(path, "wb") as file:
                file.write(data)

        except Exception as exc:
            raise RuntimeError(f"Ошибка записи файла: {exc}") from exc

    @staticmethod
    @lru_cache(maxsize=10)  # ОПТИМИЗАЦИЯ: Кэшируем чтение настроек
    def load_json(path: str) -> dict:
        data = FileManager.read(path)
        try:
            return json.loads(data.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise json.JSONDecodeError(f"Ошибка парсинга JSON: {exc}", exc.doc, exc.pos)
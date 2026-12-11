"""Итератор для датасета изображений из лабораторной работы №2."""

import csv
import os
from typing import Optional


class DatasetIterator:
    """Итератор для работы с датасетом изображений."""

    SUPPORTED_FORMATS = (".jpg", ".jpeg", ".png")

    def __init__(
        self,
        annotation_file: Optional[str] = None,
        folder_path: Optional[str] = None,
    ) -> None:
        """Инициализация итератора.

        Args:
            annotation_file: Путь к файлу аннотации CSV
            folder_path: Путь к папке с изображениями
        """
        self.paths: list[str] = []
        self.current_index: int = 0

        if annotation_file:
            self._load_from_annotation(annotation_file)
        elif folder_path:
            self._load_from_folder(folder_path)

    def _load_from_annotation(self, annotation_file: str) -> None:
        """Загружает пути из CSV файла аннотации."""
        try:
            with open(annotation_file, "r", encoding="utf-8") as file:
                reader = csv.reader(file)
                header = next(reader, None)
                if header is None:
                    return

                base_dir = os.path.dirname(os.path.abspath(annotation_file))
                for row in reader:
                    if not row:
                        continue
                    raw_path = row[0].strip()
                    if not raw_path:
                        continue

                    if os.path.exists(raw_path):
                        self.paths.append(raw_path)
                    else:
                        rel_path = os.path.join(base_dir, raw_path)
                        if os.path.exists(rel_path):
                            self.paths.append(rel_path)
        except Exception as e:
            raise Exception(f"Ошибка загрузки аннотации: {e}")

    def _load_from_folder(self, folder_path: str) -> None:
        """Загружает пути напрямую из папки."""
        try:
            for filename in sorted(os.listdir(folder_path)):
                if filename.lower().endswith(self.SUPPORTED_FORMATS):
                    full_path = os.path.join(folder_path, filename)
                    if os.path.exists(full_path):
                        self.paths.append(full_path)
        except Exception as e:
            raise Exception(f"Ошибка загрузки папки: {e}")

    def __iter__(self):
        """Возвращает итератор."""
        self.current_index = 0
        return self

    def __next__(self) -> str:
        """Возвращает следующий путь."""
        if self.current_index < len(self.paths):
            path = self.paths[self.current_index]
            self.current_index += 1
            return path
        raise StopIteration

    def __len__(self) -> int:
        """Возвращает количество изображений."""
        return len(self.paths)

    def get_current_index(self) -> int:
        """Возвращает текущий индекс (нумерация с 1 для пользователя)."""
        return self.current_index

    def has_next(self) -> bool:
        """Проверяет наличие следующего изображения."""
        return self.current_index < len(self.paths)

    def has_previous(self) -> bool:
        """Проверяет наличие предыдущего изображения."""
        return self.current_index > 1

    def get_current_image(self) -> str:
        """Возвращает текущее изображение."""
        if 0 <= self.current_index - 1 < len(self.paths):
            return self.paths[self.current_index - 1]
        return ""
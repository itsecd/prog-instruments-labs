from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator

from models import COL_ABSOLUTE_PATH


class FilePathIterator:
    """Ленивый итерируемый объект для перебора путей к файлам из CSV-аннотации."""

    def __init__(
        self,
        annotation_file: Path | str,
        column: str = COL_ABSOLUTE_PATH,
    ) -> None:
        self.annotation_file = Path(annotation_file)
        self.column = column

        if not self.annotation_file.is_file():
            raise FileNotFoundError(
                f"Файл аннотации не найден: '{self.annotation_file}'"
            )

    def __iter__(self) -> Iterator[Path]:
        """Построчно читает CSV-файл и возвращает пути из указанной колонки."""
        with self.annotation_file.open(mode="r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames or self.column not in reader.fieldnames:
                raise ValueError(
                    f"В файле '{self.annotation_file}' отсутствует колонка '{self.column}'."
                )

            for row in reader:
                raw_path = (row.get(self.column) or "").strip()
                if raw_path:
                    yield Path(raw_path)
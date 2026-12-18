from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

from models import ANNOTATION_HEADERS, AudioRecord


def ensure_directory(path: Path) -> Path:
    """Создает директорию (включая родительские), если она еще не существует."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_annotation(records: Iterable[AudioRecord], filepath: Path) -> None:
    """Сохраняет записи о скачанных аудиофайлах в CSV-файл."""
    ensure_directory(filepath.parent)

    with filepath.open(mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(ANNOTATION_HEADERS)
        for record in records:
            writer.writerow(record.to_csv_row())
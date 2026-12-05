"""Расчёт и сохранение контрольной суммы лабораторной работы."""

import hashlib
import json
from pathlib import Path
from typing import List


def calculate_checksum(row_numbers: List[int]) -> str:
    """Вычисляет MD5 номеров строк. Первая строка данных имеет номер 0."""
    row_numbers.sort()
    return hashlib.md5(json.dumps(row_numbers).encode('utf-8')).hexdigest()


def serialize_result(variant: int, checksum: str) -> None:
    """Записывает результат в файл лабораторной рядом с этим модулем."""
    result = {"variant": str(variant), "checksum": checksum}
    path = Path(__file__).with_name("result.json")
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

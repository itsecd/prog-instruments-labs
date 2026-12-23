"""Расчёт и сохранение контрольной суммы для ЛР №3."""

import hashlib
import json
from pathlib import Path


def calculate_checksum(row_numbers: list[int]) -> str:
    """Нумерация строк с данными начинается с нуля, заголовок не учитывается."""
    return hashlib.md5(json.dumps(sorted(row_numbers)).encode("utf-8")).hexdigest()


def serialize_result(variant: int, checksum: str) -> None:
    """Записать результат в файл, который проверяет GitHub Actions."""
    result = {"variant": str(variant), "checksum": checksum}
    path = Path(__file__).with_name("result.json")
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")

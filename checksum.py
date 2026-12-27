"""Вычисление контрольной суммы и сохранение результата лабораторной."""

import hashlib
import json
from pathlib import Path


def calculate_checksum(row_numbers: list[int]) -> str:
    """Вычислить MD5 от JSON-списка номеров ошибочных строк (с нуля)."""
    row_numbers.sort()
    return hashlib.md5(json.dumps(row_numbers).encode("utf-8")).hexdigest()


def serialize_result(variant: int, checksum: str) -> None:
    """Сохранить вариант и контрольную сумму в result.json рядом с модулем."""
    result = {"variant": str(variant), "checksum": checksum}
    result_path = Path(__file__).with_name("result.json")
    with result_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
        file.write("\n")


if __name__ == "__main__":
    print(calculate_checksum([1, 2, 3]))
    print(calculate_checksum([3, 2, 1]))

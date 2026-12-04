import hashlib
import json
from typing import List


def calculate_checksum(row_numbers: List[int]) -> str:
    """
    Вычисляет md5 хеш от списка целочисленных значений.

    :param row_numbers: список целочисленных номеров строк csv-файла с ошибками валидации
    :return: md5 хеш для проверки через github action
    """
    row_numbers.sort()
    return hashlib.md5(json.dumps(row_numbers).encode("utf-8")).hexdigest()


def serialize_result(variant: int, checksum: str, filepath: str = "result.json") -> None:
    """
    Сохраняет номер варианта и вычисленную контрольную сумму в result.json.

    :param variant: номер варианта
    :param checksum: контрольная сумма, вычисленная через calculate_checksum()
    :param filepath: путь к выходному JSON-файлу
    """
    payload = {
        "variant": str(variant),
        "checksum": checksum,
    }
    with open(filepath, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)

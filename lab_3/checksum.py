import hashlib
import json
from pathlib import Path
from typing import List


def calculate_checksum(row_numbers: List[int]) -> str:
    """Вычисляет MD5 списка индексов. Первая запись имеет индекс 0."""
    row_numbers.sort()
    return hashlib.md5(json.dumps(row_numbers).encode('utf-8')).hexdigest()


def serialize_result(variant: int, checksum: str) -> None:
    """Сохраняет оба поля в виде строк, как в исходном шаблоне."""
    result = {"variant": str(variant), "checksum": checksum}
    path = Path(__file__).with_name("result.json")
    with path.open("w", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")

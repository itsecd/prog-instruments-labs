import csv
import re
from pathlib import Path
from typing import Dict, List, Pattern

from checksum import calculate_checksum, serialize_result

VALIDATION_PATTERNS: Dict[str, str] = {
    "telephone": r"^\+7-\(\d{3}\)-\d{3}-\d{2}-\d{2}$",
    "height": r"^(?:0\.[5-9]\d|[12]\.\d{2})$",
    "inn": r"^\d{12}$",
    "identifier": r"^\d{2}-\d{2}/\d{2}$",
    "occupation": r"^[А-Яа-яЁёA-Za-z -]+$",
    "latitude": r"^-?(?:90(?:\.0+)?|(?:[1-8]?\d)(?:\.\d+)?)$",
    "blood_type": r"^(?:A|B|AB|O)[+\u2212]$",
    "issn": r"^\d{4}-\d{4}$",
    "uuid": r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    "date": r"^\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])$",
}


def compile_validators(patterns: Dict[str, str]) -> Dict[str, Pattern[str]]:
    """Компилирует словарь регулярных выражений для валидации столбцов."""
    return {field: re.compile(pattern) for field, pattern in patterns.items()}


def is_row_valid(row: Dict[str, str], validators: Dict[str, Pattern[str]]) -> bool:
    """Проверяет все поля одной записи CSV на соответствие шаблонам."""
    for field, validator in validators.items():
        value = row.get(field, "")
        if validator.fullmatch(value) is None:
            return False
    return True


def find_invalid_rows(
    csv_path: Path,
    validators: Dict[str, Pattern[str]],
    encoding: str = "utf-16",
    delimiter: str = ";",
) -> List[int]:
    """Возвращает отсортированный список индексов невалидных строк (нумерация с 0)."""
    invalid_rows: List[int] = []
    with csv_path.open(mode="r", encoding=encoding, newline="") as csv_file:
        reader = csv.DictReader(csv_file, delimiter=delimiter)
        for row_index, row in enumerate(reader):
            if not is_row_valid(row, validators):
                invalid_rows.append(row_index)
    return invalid_rows


def main() -> None:
    """Точка входа: валидирует CSV-файл варианта и сохраняет контрольную сумму."""
    variant = 32
    base_dir = Path(__file__).resolve().parent
    csv_path = base_dir / f"{variant}.csv"
    result_path = base_dir / "result.json"

    validators = compile_validators(VALIDATION_PATTERNS)
    invalid_rows = find_invalid_rows(csv_path, validators)
    checksum = calculate_checksum(invalid_rows)
    serialize_result(variant, checksum, str(result_path))

    print(f"Невалидных строк: {len(invalid_rows)}")
    print(f"Контрольная сумма: {checksum}")


if __name__ == "__main__":
    main()
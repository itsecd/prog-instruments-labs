import csv
import re
from pathlib import Path
from typing import Dict, List, Pattern
from checksum import calculate_checksum, serialize_result


def get_validators() -> Dict[str, Pattern[str]]:
    """Возвращает словарь скомпилированных регулярных выражений для каждого поля."""
    return {
        "email": re.compile(
            r"^[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*@[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)+$"
        ),
        "height": re.compile(r"^[12]\.\d{2}$"),
        "snils": re.compile(r"^\d{11}$"),
        "passport": re.compile(r"^\d{2} \d{2} \d{6}$"),
        "occupation": re.compile(r"^[a-zA-Zа-яА-ЯёЁ\s\-]+$"),
        "longitude": re.compile(
            r"^-?(?:180(?:\.0+)?|(?:1[0-7]\d|\d{1,2})(?:\.\d+)?)$"
        ),
        "hex_color": re.compile(r"^#[0-9a-fA-F]{6}$"),
        "issn": re.compile(r"^\d{4}-\d{4}$"),
        "locale_code": re.compile(r"^[a-z]{2}(-[a-z]{2})?$"),
        "time": re.compile(
            r"^(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d\.\d{6}$"
        ),
    }


def find_invalid_rows(csv_path: Path) -> List[int]:
    """
    Читает CSV и возвращает отсортированный список номеров строк (0-based),
    в которых есть хотя бы одно невалидное поле.
    """
    validators = get_validators()
    invalid_rows: set[int] = set()

    with open(csv_path, "r", encoding="utf-16") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row_idx, row in enumerate(reader):
            for field_name, pattern in validators.items():
                value = row.get(field_name)
                if value is None or not pattern.fullmatch(value):
                    invalid_rows.add(row_idx)
                    break

    return sorted(invalid_rows)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    csv_path = base_dir / "27.csv"
    variant = 27
    invalid = find_invalid_rows(csv_path)
    checksum = calculate_checksum(invalid)

    print(f"Найдено невалидных строк: {len(invalid)}")
    print(f"Контрольная сумма: {checksum}")

    serialize_result(variant, checksum)
    print(f"Результат записан в {base_dir / 'result.json'}")


if __name__ == "__main__":
    main()
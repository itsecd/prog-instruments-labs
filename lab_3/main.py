import argparse
import csv
import hashlib
import json
import re
from pathlib import Path


VARIANT = 47
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "47.csv"
RESULT_PATH = BASE_DIR / "result.json"

PATTERNS = {
    # Email
    "email": re.compile(
        r"[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*@"
        r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+"
        r"[A-Za-z]{2,}"
    ),

    # Рост человека
    "height": re.compile(r"(?:1\.\d{2}|2\.00)"),

    # ИНН
    "inn": re.compile(r"\d{12}"),

    # Паспорт
    "passport": re.compile(r"\d{2} \d{2} \d{6}"),

    # Название профессии
    "occupation": re.compile(
        r"[A-Za-zА-Яа-яЁё]+(?:[ -][A-Za-zА-Яа-яЁё]+)*"
    ),

    # # Широта WGS84
    "latitude": re.compile(
        r"-?(?:90(?:\.0+)?|(?:[1-8]?\d)(?:\.\d+)?)"
    ),

    # Цвет в формате #RRGGBB
    "hex_color": re.compile(r"#[0-9a-fA-F]{6}"),

    # ISSN
    "issn": re.compile(r"\d{4}-\d{4}"),

    # UUID
    "uuid": re.compile(
        r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-"
        r"[0-9a-fA-F]{12}"
    ),

    # Время в формате HH:MM:SS.ssssss
    "time": re.compile(
        r"(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d\.\d{6}"
    ),
}


def calculate_checksum(row_numbers: list[int]) -> str:
    """Вычисляет MD5 для списка ошибочных строк."""
    sorted_rows = sorted(row_numbers)
    serialized_rows = json.dumps(sorted_rows)
    return hashlib.md5(serialized_rows.encode("utf-8")).hexdigest()


def validate_csv(csv_path: Path) -> tuple[int, dict[str, int], list[int]]:
    """Проверяет строки CSV."""
    row_count = 0
    errors_by_field = {field: 0 for field in PATTERNS}
    invalid_rows = []

    with csv_path.open("r", encoding="utf-16", newline="") as csv_file:
        reader = csv.DictReader(csv_file, delimiter=";", strict=True)

        if reader.fieldnames != list(PATTERNS):
            raise ValueError(
                "Заголовки CSV не совпадают с ожидаемыми. "
                f"Получено: {reader.fieldnames}"
            )

        for row_index, row in enumerate(reader):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(
                    f"В строке данных с индексом {row_index} "
                    "неверное количество ячеек."
                )

            row_has_error = False

            for field, pattern in PATTERNS.items():
                value = row[field]

                if pattern.fullmatch(value) is None:
                    errors_by_field[field] += 1
                    row_has_error = True

            if row_has_error:
                invalid_rows.append(row_index)

            row_count += 1

    return row_count, errors_by_field, invalid_rows


def save_result(checksum: str, output_path: Path) -> None:
    """Записывает результат в JSON."""
    result = {
        "variant": VARIANT,
        "checksum": checksum,
    }

    output_path.write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )


def parse_arguments() -> argparse.Namespace:
    """Обрабатывает аргументы командной строки"""
    parser = argparse.ArgumentParser(
        description="Проверка CSV для лабораторной работы № 3, вариант 47."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        default=CSV_PATH,
        help="Путь к CSV-файлу.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULT_PATH,
        help="Путь к result.json.",
    )
    return parser.parse_args()


def main() -> None:
    """Запускает проверку и выводит статистику."""
    args = parse_arguments()

    row_count, errors_by_field, invalid_rows = validate_csv(args.csv_path)
    checksum = calculate_checksum(invalid_rows)
    save_result(checksum, args.output)

    print(f"Проверено строк: {row_count}")
    print(f"Проверено столбцов: {len(PATTERNS)}")
    print("\nКоличество невалидных значений по столбцам:")

    for field, error_count in errors_by_field.items():
        print(f"  {field}: {error_count}")

    print(f"\nВсего невалидных ячеек: {sum(errors_by_field.values())}")
    print(f"Уникальных строк с ошибками: {len(invalid_rows)}")
    print(f"Контрольная сумма: {checksum}")
    print(f"Результат сохранён в: {args.output}")


if __name__ == "__main__":
    main()

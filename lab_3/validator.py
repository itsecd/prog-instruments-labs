"""Валидация csv-файла варианта 95 регулярными выражениями."""

import argparse
import csv
import re
from pathlib import Path

from checksum import calculate_checksum, serialize_result

VARIANT = 95
DEFAULT_CSV = Path(__file__).resolve().parent / "95.csv"

PATTERNS: dict[str, re.Pattern[str]] = {
    name: re.compile(pattern)
    for name, pattern in {
        "email": (
            r"[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*"
            r"@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}"
        ),
        "height": r"[12]\.\d{2}",
        "inn": r"\d{12}",
        "passport": r"\d{2} \d{2} \d{6}",
        "occupation": r"[A-Za-zА-Яа-яЁё]+(?:[ -][A-Za-zА-Яа-яЁё]+)*",
        "latitude": r"-?(?:90(?:\.0+)?|[1-8]?\d(?:\.\d+)?)",
        "hex_color": r"#[0-9a-f]{6}",
        "issn": r"\d{4}-\d{4}",
        "uuid": r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}",
        "time": r"(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d\.\d{6}",
    }.items()
}


def read_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    """
    Читает csv-файл с разделителем «;».

    :param path: путь к файлу (UTF-16, как его выдают на диске)
    :return: заголовки столбцов и строки с данными
    """
    with path.open(encoding="utf-16", newline="") as file:
        header, *rows = csv.reader(file, delimiter=";")
    return header, rows


def is_valid_row(header: list[str], row: list[str]) -> bool:
    """
    Проверяет каждую ячейку строки шаблоном её столбца.

    :param header: названия столбцов
    :param row: значения ячеек
    :return: True, если все ячейки валидны
    """
    return len(row) == len(header) and all(
        PATTERNS[column].fullmatch(value) is not None
        for column, value in zip(header, row, strict=True)
    )


def find_invalid_rows(header: list[str], rows: list[list[str]]) -> list[int]:
    """
    Находит номера невалидных строк, нумерация данных с нуля.

    :param header: названия столбцов
    :param rows: строки с данными
    :return: номера строк, в которых есть хотя бы одна ошибка
    """
    return [
        number
        for number, row in enumerate(rows)
        if not is_valid_row(header, row)
    ]


def main() -> None:
    """Валидирует файл, считает контрольную сумму и пишет result.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", nargs="?", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()

    header, rows = read_rows(args.csv_path)
    invalid_rows = find_invalid_rows(header, rows)
    checksum = calculate_checksum(invalid_rows)
    serialize_result(VARIANT, checksum)

    print(f"Строк с данными: {len(rows)}, невалидных: {len(invalid_rows)}")
    print(f"Контрольная сумма: {checksum}")


if __name__ == "__main__":
    main()

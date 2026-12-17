import argparse
import csv
import re
from pathlib import Path
from typing import List, Sequence

from checksum import calculate_checksum, serialize_result


EMAIL_RE = re.compile(
    r"^[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*@"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)+$"
)

HEIGHT_RE = re.compile(
    r"^(?:0\.[5-9]\d|1\.\d{2}|2\.[0-4]\d|2\.50)$"
)

SNILS_RE = re.compile(r"^\d{11}$")

PASSPORT_RE = re.compile(r"^\d{2} \d{2} \d{6}$")

OCCUPATION_RE = re.compile(
    r"^[A-Za-zА-Яа-яЁё]+(?:[ -][A-Za-zА-Яа-яЁё]+)*$"
)

LONGITUDE_RE = re.compile(
    r"^-?(?:(?:1[0-7]\d|[0-9]?\d)(?:\.\d+)?|180(?:\.0+)?)$"
)

HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")

ISSN_RE = re.compile(r"^\d{4}-\d{3}[\dXx]$")

LOCALE_CODE_RE = re.compile(r"^[a-z]{2,3}(?:-[a-z]{2})?$")

TIME_RE = re.compile(
    r"^(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d\.\d{6}$"
)

FIELD_VALIDATORS = (
    EMAIL_RE.fullmatch,
    HEIGHT_RE.fullmatch,
    SNILS_RE.fullmatch,
    PASSPORT_RE.fullmatch,
    OCCUPATION_RE.fullmatch,
    LONGITUDE_RE.fullmatch,
    HEX_COLOR_RE.fullmatch,
    ISSN_RE.fullmatch,
    LOCALE_CODE_RE.fullmatch,
    TIME_RE.fullmatch,
)


def is_valid_row(row: Sequence[str]) -> bool:
    if len(row) != len(FIELD_VALIDATORS):
        return False

    return all(
        validator(value) is not None
        for validator, value in zip(FIELD_VALIDATORS, row)
    )


def detect_encoding(csv_path: Path) -> str:
    with csv_path.open("rb") as file:
        head = file.read(4)

    if head.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if head.startswith(b"\xff\xfe\x00\x00"):
        return "utf-32-le"
    if head.startswith(b"\x00\x00\xfe\xff"):
        return "utf-32-be"
    if head.startswith(b"\xff\xfe") or head.startswith(b"\xfe\xff"):
        return "utf-16"
    return "utf-8"


def find_invalid_rows(csv_path: Path) -> List[int]:
    invalid_rows: List[int] = []
    encoding = detect_encoding(csv_path)
    print(f"Кодировка файла: {encoding}")

    with csv_path.open("r", encoding=encoding, newline="") as file:
        reader = csv.reader(file, delimiter=";")
        header = next(reader, None)
        print(f"Заголовок: {header}")

        for row_number, row in enumerate(reader):
            if not is_valid_row(row):
                invalid_rows.append(row_number)

    return invalid_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--variant", type=int, required=True)
    args = parser.parse_args()

    invalid_rows = find_invalid_rows(args.csv_path)
    checksum = calculate_checksum(invalid_rows)

    serialize_result(args.variant, checksum)

    print(f"Невалидных строк: {len(invalid_rows)}")
    print(f"Контрольная сумма: {checksum}")


if __name__ == "__main__":
    main()
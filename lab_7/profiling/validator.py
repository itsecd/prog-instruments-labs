import csv
import re
from pathlib import Path

from checksum import calculate_checksum, serialize_result


PATTERNS = {
    "email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "height": r"[12]\.\d{1,2}",
    "inn": r"\d{12}",
    "passport": r"\d{2} \d{2} \d{6}",
    "occupation": r"[А-ЯЁа-яёA-Za-z][А-ЯЁа-яёA-Za-z \-()]*",
    "latitude": r"-?(?:[0-8]?\d(?:\.\d+)?|90(?:\.0+)?)",
    "hex_color": r"#[0-9a-fA-F]{6}",
    "issn": r"\d{4}-\d{3}[\dX]",
    "uuid": (
        r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-"
        r"[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
    ),
    "time": r"(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d\.\d{6}",
}

COMPILED_PATTERNS = {
    field: re.compile(pattern)
    for field, pattern in PATTERNS.items()
}


def validate_file(path: Path) -> tuple[list[int], dict[str, int]]:
    invalid_rows = []
    errors = dict.fromkeys(PATTERNS, 0)

    with path.open(encoding="utf-16", newline="") as file:
        reader = csv.reader(file, delimiter=";")
        header = next(reader, None)

        if header is None:
            return invalid_rows, errors

        checks = [
            (field, header.index(field), pattern)
            for field, pattern in COMPILED_PATTERNS.items()
        ]

        for index, row in enumerate(reader):
            invalid = False

            for field, column_index, pattern in checks:
                if not pattern.fullmatch(row[column_index]):
                    errors[field] += 1
                    invalid = True

            if invalid:
                invalid_rows.append(index)

    return invalid_rows, errors


def main() -> None:
    path = Path(__file__).with_name("23.csv")
    invalid_rows, errors = validate_file(path)

    for field, count in errors.items():
        print(f"{field}: {count}")

    print(f"Невалидных строк: {len(invalid_rows)}")

    checksum = calculate_checksum(invalid_rows)
    print(f"Контрольная сумма: {checksum}")
    serialize_result(23, checksum)


if __name__ == "__main__":
    main()
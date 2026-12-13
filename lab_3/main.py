import csv
import re
from pathlib import Path

from checksum import calculate_checksum, serialize_result


BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "50.csv"
VARIANT = 50

OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"

PATTERNS = {
    "telephone": re.compile(r"\+7-\(\d{3}\)-\d{3}-\d{2}-\d{2}"),
    "http_status_message": re.compile(
        r"[1-5]\d{2} [A-Za-z]+(?: [A-Za-z]+)*"
    ),
    "snils": re.compile(r"\d{11}"),
    "identifier": re.compile(r"\d{2}-\d{2}/\d{2}"),
    "ip_v4": re.compile(rf"{OCTET}(?:\.{OCTET}){{3}}"),
    "longitude": re.compile(
        r"-?(?:180(?:\.0+)?|(?:1[0-7]\d|[1-9]?\d)(?:\.\d+)?)"
    ),
    "blood_type": re.compile(r"(?:AB|A|B|O)[+−]"),
    "isbn": re.compile(r"(?:\d{3}-)?\d-\d{5}-\d{3}-\d"),
    "locale_code": re.compile(r"[a-z]{2}(?:-[a-z]{2})?"),
    "date": re.compile(
        r"\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])"
    ),
}


def find_invalid_rows(file_path: Path) -> tuple[list[int], dict[str, int]]:
    """Возвращает номера невалидных строк и число ошибок по столбцам."""
    invalid_rows = []
    error_counts = {column: 0 for column in PATTERNS}

    with file_path.open(encoding="utf-16", newline="") as csv_file:
        reader = csv.DictReader(csv_file, delimiter=";")
        missing_columns = PATTERNS.keys() - (reader.fieldnames or [])

        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"В CSV отсутствуют столбцы: {missing}")

        for row_number, row in enumerate(reader):
            row_is_invalid = False

            for column, pattern in PATTERNS.items():
                if pattern.fullmatch(row[column]) is None:
                    error_counts[column] += 1
                    row_is_invalid = True

            if row_is_invalid:
                invalid_rows.append(row_number)

    return invalid_rows, error_counts


def main() -> None:
    """Проверяет CSV и сохраняет контрольную сумму в result.json."""
    invalid_rows, error_counts = find_invalid_rows(CSV_PATH)
    checksum = calculate_checksum(invalid_rows)
    serialize_result(VARIANT, checksum)

    for column, count in error_counts.items():
        print(f"{column}: {count} ошибок")

    print(f"Всего невалидных строк: {len(invalid_rows)}")
    print(f"Контрольная сумма: {checksum}")


if __name__ == "__main__":
    main()
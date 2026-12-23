import csv
import json
import re
from collections import Counter
from pathlib import Path
from checksum import calculate_checksum

COLUMN_PATTERNS = {
    "email":       r"^[a-zA-Z0-9_%+-]+(?:\.[a-zA-Z0-9_%+-]+)*@[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*\.[a-zA-Z]{2,}$",
    "height":      r"^(?:0\.[5-9]\d|1\.\d{2}|2\.[0-4]\d|2\.50)$",
    "snils":       r"^\d{11}$",
    "passport":    r"^\d{2} \d{2} \d{6}$",
    "occupation":  r"^[А-Яа-яЁёA-Za-z]+(?:[ -][А-Яа-яЁёA-Za-z]+)*$",
    "longitude":   r"^-?(?:180(?:\.0+)?|(?:1[0-7]\d|\d{1,2})(?:\.\d+)?)$",
    "hex_color":   r"^#[0-9a-fA-F]{6}$",
    "issn":        r"^\d{4}-\d{3}[\dX]$",
    "locale_code": r"^[a-z]{2}(?:-[a-z]{2})?$",
    "time":        r"^(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d\.\d{6}$",
}

BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "83.csv"
RESULT_FILE = BASE_DIR / "result.json"


def detect_encoding(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    try:
        raw.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        return "cp1251"


def read_rows(file_path: Path):
    raw = file_path.read_bytes()
    text = raw.decode(detect_encoding(raw))
    delimiter = ";" if ";" in text.splitlines()[0] else ","
    return list(csv.reader(text.splitlines(), delimiter=delimiter))


def validate_row(row, header_keys):
    for col_name, value in zip(header_keys, row):
        pattern = COLUMN_PATTERNS.get(col_name)
        if pattern is None:
            continue
        if not re.fullmatch(pattern, value):
            return False
    return True


def validate_data(rows):
    header_keys = [h.strip().lower() for h in rows[0]]
    invalid_rows = []
    error_counter = Counter()

    for idx, row in enumerate(rows[1:]):
        row_invalid = False
        for col_name, value in zip(header_keys, row):
            pattern = COLUMN_PATTERNS.get(col_name)
            if pattern is None:
                continue
            if not re.fullmatch(pattern, value):
                error_counter[col_name] += 1
                row_invalid = True
        if row_invalid:
            invalid_rows.append(idx)

    return invalid_rows, error_counter


def save_result(variant: int, checksum: str, output_path: Path):
    result = {"variant": str(variant), "checksum": checksum}
    with output_path.open("w", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)


def main():
    rows = read_rows(CSV_FILE)
    invalid_rows, error_counter = validate_data(rows)
    checksum = calculate_checksum(invalid_rows)
    save_result(83, checksum, RESULT_FILE)

    print("Ошибок по колонкам:", dict(error_counter))
    print(f"Невалидных строк: {len(invalid_rows)}")
    print(f"Контрольная сумма: {checksum}")


if __name__ == "__main__":
    main()

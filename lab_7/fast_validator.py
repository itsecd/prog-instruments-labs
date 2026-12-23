import csv
import json
import re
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

COMPILED_PATTERNS = {
    key: re.compile(pattern) for key, pattern in COLUMN_PATTERNS.items()
}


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


def iter_rows(file_path):
    with open(file_path, "rb") as f:
        raw = f.read()
    text = raw.decode(detect_encoding(raw))
    delimiter = ";" if ";" in text.splitlines()[0] else ","
    reader = csv.reader(text.splitlines(), delimiter=delimiter)
    header = next(reader)
    header_keys = [h.strip().lower() for h in header]
    return header_keys, reader


def validate_row(row, header_keys, compiled_patterns):
    for col_name, value in zip(header_keys, row):
        pattern = compiled_patterns.get(col_name)
        if pattern is None:
            continue
        if not pattern.fullmatch(value):
            return False
    return True


def validate_data(file_path):
    header_keys, reader = iter_rows(file_path)
    compiled = {k: COMPILED_PATTERNS[k] for k in header_keys if k in COMPILED_PATTERNS}
    invalid_rows = []
    for idx, row in enumerate(reader):
        if not validate_row(row, header_keys, compiled):
            invalid_rows.append(idx)
    return invalid_rows


def main():
    invalid = validate_data("83.csv")
    checksum = calculate_checksum(invalid)

    result = {"variant": "83", "checksum": checksum}
    with open("result.json", "w", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)

    print(f"Невалидных строк: {len(invalid)}")
    print(f"Контрольная сумма: {checksum}")


if __name__ == "__main__":
    main()
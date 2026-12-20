import csv
import json
import re
from collections import Counter
from checksum import calculate_checksum

COLUMN_PATTERNS = {
    "email":        r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$",
    "height":       r"^[0-2]\.\d{2}$",
    "snils":        r"^\d{11}$",
    "passport":     r"^\d{2} \d{2} \d{6}$",
    "occupation":   r"^[А-Яа-яЁёA-Za-z]+(?:[ -][А-Яа-яЁёA-Za-z]+)*$",
    "longitude":    r"^-?(?:180(?:\.\d+)?|(?:1[0-7]\d|\d{1,2})(?:\.\d+)?)$",
    "hex_color":    r"^#[0-9a-fA-F]{6}$",
    "issn":         r"^\d{4}-\d{4}$",
    "locale_code":  r"^[a-z]{2}(?:-[a-z]{2})?$",
    "time":         r"^(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d\.\d{6}$",
}


def read_rows(file_path):
    with open(file_path, "rb") as f:
        raw = f.read()

    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        enc = "utf-16"
    elif raw.startswith(b"\xef\xbb\xbf"):
        enc = "utf-8-sig"
    else:
        try:
            raw.decode("utf-8")
            enc = "utf-8"
        except UnicodeDecodeError:
            enc = "cp1251"

    text = raw.decode(enc)
    delimiter = ";" if ";" in text.splitlines()[0] else ","
    return list(csv.reader(text.splitlines(), delimiter=delimiter))


def main():
    CSV_FILE = "83.csv"
    VARIANT = 83

    rows = read_rows(CSV_FILE)
    header = [h.strip().lower() for h in rows[0]]

    invalid_rows = []
    error_counter = Counter()
    bad_samples = {"locale_code": [], "occupation": []}

    for idx, row in enumerate(rows[1:]):
        row_invalid = False
        for col_name, value in zip(header, row):
            pattern = COLUMN_PATTERNS.get(col_name)
            if pattern is None:
                continue
            val = value.strip()
            if not re.fullmatch(pattern, val):
                error_counter[col_name] += 1
                row_invalid = True
                if col_name in bad_samples and len(bad_samples[col_name]) < 15 and val not in bad_samples[col_name]:
                    bad_samples[col_name].append(val)
        if row_invalid:
            invalid_rows.append(idx)

    checksum = calculate_checksum(invalid_rows)

    result = {"variant": str(VARIANT), "checksum": checksum}
    with open("result.json", "w", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)

    print("Ошибок по колонкам:", dict(error_counter))
    print("locale_code bad samples:", bad_samples["locale_code"])
    print("occupation bad samples:", bad_samples["occupation"])
    print(f"Невалидных строк: {len(invalid_rows)}")
    print(f"Контрольная сумма: {checksum}")


if __name__ == "__main__":
    main()

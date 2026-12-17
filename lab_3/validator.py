import csv
import re

import checksum


PATTERNS = {
    "telephone": re.compile(r"\+7-\([0-9]{3}\)-[0-9]{3}-[0-9]{2}-[0-9]{2}"),
    "height": re.compile(r"[12]\.[0-9]{2}"),
    "inn": re.compile(r"[0-9]{12}"),
    "identifier": re.compile(r"[0-9]{2}-[0-9]{2}/[0-9]{2}"),
    "occupation": re.compile(r"[a-zA-Zа-яА-ЯёЁ-]+(?: [a-zA-Zа-яА-ЯёЁ-]+)*"),
    "latitude": re.compile(r"-?(?:[0-8]?[0-9](?:\.[0-9]+)?|90(?:\.0+)?)"),
    "blood_type": re.compile(r"(?:AB|A|B|O)[+−]"),
    "issn": re.compile(r"[0-9]{4}-[0-9]{4}"),
    "uuid": re.compile(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"),
    "date": re.compile(r"[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])"),
}


def is_valid(row):
    for field, pattern in PATTERNS.items():
        value = row[field]
        if not pattern.fullmatch(value):
            return False
    return True


def main():
    wrong_rows = []

    with open("72.csv", encoding="utf-16", newline="") as file:
        reader = csv.DictReader(file, delimiter=";")
        for index, row in enumerate(reader):
            if not is_valid(row):
                wrong_rows.append(index)

    checksum_calc = checksum.calculate_checksum(wrong_rows)
    checksum.serialize_result(72, checksum_calc)


if __name__ == "__main__":
    main()
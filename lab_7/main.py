import csv
import re

from checksum import calculate_checksum, serialize_result

PATTERNS = {
    "telephone": re.compile(r"^[+]7?-[(][0-9]{3}[)]-[0-9]{3}-[0-9]{2}-[0-9]{2}$"),
    "height": re.compile(r"^[0-9][.][0-9]{2}$"),
    "snils": re.compile(r"^[0-9]{11}$"),
    "identifier": re.compile(r"^[0-9]{2}-[0-9]{2}/[0-9]{2}$"),
    "occupation": re.compile(r"^[a-zA-Zа-яА-Я- ]+$"),
    "longitude": re.compile(r"^-?([0-9]|[1-9][0-9]|1[0-8][0-9])[.][0-9]{1,6}$"),
    "blood_type": re.compile(r"^(O|A|B|AB)[+\u2212]$"),
    "issn": re.compile(r"^[0-9]{4}-[0-9]{4}$"),
    "locale_code": re.compile(r"^[a-z]{2,3}(-[a-zA-Z]+){0,2}$"),
    "date": re.compile(r"^[0-9]{4}-(0[1-9]|1[0-2])-([0-2][0-9]|3[0-1])$"),
}


def main(filename: str) -> None:
    invalid_rows = []

    with open(filename, encoding="utf-16") as f:
        reader = csv.reader(f, delimiter=";", quotechar='"')
        header = next(reader)
        validators = [PATTERNS[name].match for name in header]
        # Обращение к функциям выражений напрямую по индексам

        for i, row in enumerate(reader):
            for value, match in zip(row, validators):
                if not match(value):
                    invalid_rows.append(i)
                    break
    print("Найдено неверных записей:", len(invalid_rows))
    print("Контрольная сумма:", checksum := calculate_checksum(invalid_rows))
    serialize_result(4, checksum)


if __name__ == "__main__":
    main("./4.csv")
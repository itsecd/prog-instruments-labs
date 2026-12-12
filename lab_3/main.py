import csv
import re

from checksum import calculate_checksum, serialize_result

# 1. email
EMAIL_RE = re.compile(
    r"^[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*@"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+[A-Za-z]{2,}$"
)

# 2. telephone: +7-(969)-765-17-05
TELEPHONE_RE = re.compile(r"^\+7-\(\d{3}\)-\d{3}-\d{2}-\d{2}$")

# 3. http_status_message: 200 OK, 226 IM Used
HTTP_STATUS_RE = re.compile(r"^[1-5]\d{2} [A-Za-z][A-Za-z ]*[A-Za-z]$")

# 4. height: 1.76, 2.00 (человеческий рост)
HEIGHT_RE = re.compile(r"^(?:1\.\d{2}|2\.00)$")

# 5. snils: 11 цифр подряд
SNILS_RE = re.compile(r"^\d{11}$")

# 6. inn: 12 цифр подряд
INN_RE = re.compile(r"^\d{12}$")

# 7. passport: 27 17 117724
PASSPORT_RE = re.compile(r"^\d{2} \d{2} \d{6}$")

# 8. identifier: 62-71/26
IDENTIFIER_RE = re.compile(r"^\d{2}-\d{2}/\d{2}$")

# 9. ip_v4: 19.121.223.58
IPV4_RE = re.compile(
    r"^(?:(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)$"
)

# 10. occupation: кириллица/латиница, пробел и дефис
OCCUPATION_RE = re.compile(
    r"^[A-Za-zА-Яа-яЁё]+(?:[ -][A-Za-zА-Яа-яЁё]+)*$"
)

# 11. longitude: WGS84, -180..180
LONGITUDE_RE = re.compile(
    r"^-?(?:180(?:\.0+)?|(?:1[0-7]\d|[1-9]?\d)(?:\.\d+)?)$"
)

# 12. latitude: WGS84, -90..90
LATITUDE_RE = re.compile(
    r"^-?(?:90(?:\.0+)?|[1-8]?\d(?:\.\d+)?)$"
)

# 13. hex_color: #d8346b
HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")

# 14. blood_type: AB+, O- (учитываем \u2212)
BLOOD_TYPE_RE = re.compile(r"^(?:A|B|AB|O)[+\u2212-]$")

# 15. isbn: 13- или 10-значный
ISBN_RE = re.compile(
    r"^(?:\d{3}-\d-\d{5}-\d{3}-\d|\d-\d{3}-\d{5}-[\dXx])$"
)

# 16. issn: 1931-0891
ISSN_RE = re.compile(r"^\d{4}-\d{3}[\dXx]$")

# 17. locale_code: es-uy, xh
LOCALE_CODE_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z]{2,4})?$")

# 18. uuid: канонический, допускаем верхний регистр
UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)

# 19. time: 18:24:12.734883
TIME_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d\.\d{6}$")

# 20. date: 2000-02-14
DATE_RE = re.compile(r"^\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])$")


PATTERNS = {
    "email": EMAIL_RE,
    "telephone": TELEPHONE_RE,
    "http_status_message": HTTP_STATUS_RE,
    "height": HEIGHT_RE,
    "snils": SNILS_RE,
    "inn": INN_RE,
    "passport": PASSPORT_RE,
    "identifier": IDENTIFIER_RE,
    "ip_v4": IPV4_RE,
    "occupation": OCCUPATION_RE,
    "longitude": LONGITUDE_RE,
    "latitude": LATITUDE_RE,
    "hex_color": HEX_COLOR_RE,
    "blood_type": BLOOD_TYPE_RE,
    "isbn": ISBN_RE,
    "issn": ISSN_RE,
    "locale_code": LOCALE_CODE_RE,
    "uuid": UUID_RE,
    "time": TIME_RE,
    "date": DATE_RE,
}


def is_valid(column: str, value: str | None) -> bool:
    """Проверяет значение ячейки регулярным выражением для столбца."""
    if value is None:
        return False
    pattern = PATTERNS.get(column)
    if pattern is None:
        return False
    return pattern.fullmatch(value) is not None


def validate_csv(csv_path: str) -> str:
    """Валидирует CSV и возвращает контрольную сумму по невалидным строкам."""
    invalid_rows: list[int] = []

    with open(csv_path, newline="", encoding="utf-16") as csv_file:
        reader = csv.DictReader(csv_file, delimiter=";")

        for row_index, row in enumerate(reader):
            for column, value in row.items():
                if column is None:
                    continue
                column = column.strip()
                if not is_valid(column, value):
                    invalid_rows.append(row_index)
                    break

    checksum = calculate_checksum(list(invalid_rows))
    print(f"Невалидных строк: {len(invalid_rows)}")
    print(f"Контрольная сумма: {checksum}")
    return checksum


def main() -> None:
    variant = 48
    checksum = validate_csv(f"{variant}.csv")
    serialize_result(variant, checksum)


if __name__ == "__main__":
    main()
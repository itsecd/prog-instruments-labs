import csv
import re
from checksum import calculate_checksum, serialize_result

# 1. telephone
PHONE_RE = re.compile(r'^\+7-\(\d{3}\)-\d{3}-\d{2}-\d{2}$')

# 2. http_status_message
HTTP_RE = re.compile(r'^\d{3} [A-Za-z].*$')

# 3. snils
SNILS_RE = re.compile(r'^\d{11}$')

# 4. identifier
IDENTIFIER_RE = re.compile(r'^\d{2}-\d{2}/\d{2}$')

# 5. ip_v4
IPV4_RE = re.compile(
    r'^(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}'
    r'(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)$'
)

# 6. longitude
LONGITUDE_RE = re.compile(r'^-?\d+\.\d+$')

# 7. blood_type
BLOOD_RE = re.compile(r'^(?:A|B|AB|O)[+\-\u2212]$')

# 8. isbn (базовая регулярка, детальная проверка внутри функции)
ISBN_RE = re.compile(r'^[\d-]{10,17}$')

LOCALE_RE = re.compile(r'^[a-z]{2,3}(?:-[a-z]{2,4})?$')

DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')

# Словарь всех валидаторов
VALIDATORS = {
    'telephone': PHONE_RE,
    'http_status_message': HTTP_RE,
    'snils': SNILS_RE,
    'identifier': IDENTIFIER_RE,
    'ip_v4': IPV4_RE,
    'longitude': LONGITUDE_RE,
    'blood_type': BLOOD_RE,
    'isbn': ISBN_RE,
    'locale_code': LOCALE_RE,
    'date': DATE_RE,
}


def is_valid_isbn(value: str) -> bool:
    """
    Строгая проверка ISBN:
    - должен содержать дефисы
    - состоять только из цифр и дефисов
    - после удаления дефисов должно быть 10 или 13 символов
    - для 10-значного последний символ может быть цифрой или X
    - для 13-значного все символы цифры
    """
    if not re.fullmatch(r'[\d-]+', value):
        return False
    if '-' not in value:
        return False
    digits = value.replace('-', '')
    if len(digits) == 10:
        return bool(re.fullmatch(r'\d{9}[\dX]', digits))
    if len(digits) == 13:
        return bool(re.fullmatch(r'\d{13}', digits))
    return False


def is_valid_row(row: dict) -> bool:
    """
    Проверяет одну строку по всем столбцам.
    Возвращает True, если строка полностью валидна.
    """
    for col, pattern in VALIDATORS.items():
        val = row[col]
        if col == 'isbn':
            if not is_valid_isbn(val):
                return False
        else:
            if not pattern.fullmatch(val):
                return False
    return True


def find_invalid_rows(csv_path: str) -> list[int]:
    """
    Возвращает список номеров строк (начиная с 0), в которых есть хотя бы одна ошибка.
    """
    invalid_rows = []
    with open(csv_path, 'r', encoding='utf-16') as f:  # учтена кодировка UTF-16
        reader = csv.DictReader(f, delimiter=';')
        for idx, row in enumerate(reader, start=0):
            if not is_valid_row(row):
                invalid_rows.append(idx)
    return invalid_rows


def print_diagnostics(csv_path: str) -> None:
    """
    Выводит количество ошибок по каждому столбцу для отладки.
    """
    col_errors = {col: 0 for col in VALIDATORS}
    with open(csv_path, 'r', encoding='utf-16') as f:
        reader = csv.DictReader(f, delimiter=';')
        for row in reader:
            for col, pattern in VALIDATORS.items():
                if col == 'isbn':
                    if not is_valid_isbn(row[col]):
                        col_errors[col] += 1
                else:
                    if not pattern.fullmatch(row[col]):
                        col_errors[col] += 1

    print("Ошибок по столбцам:")
    for col, cnt in col_errors.items():
        print(f"  {col}: {cnt}")


if __name__ == '__main__':
    csv_path = '34 (1).csv'
    variant_number = 34

    print_diagnostics(csv_path)

    invalid = find_invalid_rows(csv_path)
    print(f'\nНевалидных строк всего: {len(invalid)}')
    print(f'Первые 10 номеров: {invalid[:10]}')

    checksum = calculate_checksum(invalid)
    print(f'Контрольная сумма: {checksum}')

    serialize_result(variant_number, checksum)
    print('\nФайл result.json успешно обновлен!')
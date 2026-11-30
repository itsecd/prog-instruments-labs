import csv
import re
from pathlib import Path

from checksum import calculate_checksum, serialize_result


VARIANT = 55
PATTERNS = {
    'email': r'[a-zA-Z0-9]+(?:\.[a-zA-Z0-9]+)*@'
             r'[a-zA-Z0-9]+(?:\.[a-zA-Z0-9]+)+',
    'height': r'[0-2]\.[0-9]{2}',
    'inn': r'[0-9]{12}',
    'passport': r'[0-9]{2} [0-9]{2} [0-9]{6}',
    'occupation': r'[a-zA-Zа-яА-ЯёЁ]+(?:[ -][a-zA-Zа-яА-ЯёЁ]+)*',
    'latitude': r'-?(?:[0-8]?[0-9](?:\.[0-9]+)?|90(?:\.0+)?|'
                r'[0-9](?:\.[0-9]+)?[eE]-[0-9]+)',
    'hex_color': r'#[0-9a-fA-F]{6}',
    'issn': r'[0-9]{4}-[0-9]{4}',
    'uuid': r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}',
    'time': r'(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]\.[0-9]{6}',
}


def find_invalid_rows(path: Path) -> list[int]:
    invalid_rows = []
    with path.open(encoding='utf-16', newline='') as file:
        reader = csv.DictReader(file, delimiter=';')
        for number, row in enumerate(reader):
            for field, pattern in PATTERNS.items():
                if not re.fullmatch(pattern, row[field]):
                    invalid_rows.append(number)
                    break
    return invalid_rows


def main() -> None:
    path = Path(__file__).with_name(f'{VARIANT}.csv')
    invalid_rows = find_invalid_rows(path)
    checksum = calculate_checksum(invalid_rows)
    serialize_result(VARIANT, checksum)
    print(f'Невалидных строк: {len(invalid_rows)}')
    print(f'Контрольная сумма: {checksum}')


if __name__ == '__main__':
    main()

import csv
import re
from pathlib import Path

from checksum import calculate_checksum, serialize_result

VARIANT = 45
CSV_PATH = Path(__file__).with_name(f"{VARIANT}.csv")

OCTET = r"(?:[1-9]?\d|1\d{2}|2[0-4]\d|25[0-5])"
FORMATS = {
    "email": r"[a-z0-9]+(?:\.[a-z0-9]+)*@(?:[a-z0-9]+\.)+[a-z]{2,}",
    "http_status_message": r"[1-5]\d{2} [a-z]+(?:[ '-][a-z]+)*",
    "inn": r"\d{12}",
    "passport": r"\d{2} \d{2} \d{6}",
    "ip_v4": rf"(?:{OCTET}\.){{3}}{OCTET}",
    "latitude": r"-?(?:90(?:\.0+)?|[1-8]?\d(?:\.\d+)?)",
    "hex_color": r"#[a-f0-9]{6}",
    "isbn": r"(?:\d{3}-)?\d-\d{5}-\d{3}-\d",
    "uuid": r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}",
    "time": r"(?:[01]\d|2[0-3])(?::[0-5]\d){2}\.\d{6}",
}


def prepare_patterns(columns: list[str]) -> list[re.Pattern]:
    """Располагает выражения в порядке столбцов исходного файла."""
    if sorted(columns) != sorted(FORMATS):
        raise ValueError("Ожидались столбцы CSV для варианта 45.")

    flags = re.ASCII | re.IGNORECASE
    return [re.compile(FORMATS[name], flags) for name in columns]


def is_valid_row(row: list[str], patterns: list[re.Pattern]) -> bool:
    """Проверяет число полей и формат каждого значения в записи."""
    if len(row) != len(patterns):
        return False

    for value, pattern in zip(row, patterns):
        if not pattern.fullmatch(value):
            return False
    return True


def find_invalid_rows(path: Path) -> list[int]:
    """Возвращает индексы записей, где хотя бы одно поле ошибочно."""
    with path.open(encoding="utf-16", newline="") as source:
        reader = csv.reader(source, delimiter=";")
        patterns = prepare_patterns(next(reader, []))
        return [
            index
            for index, row in enumerate(reader)
            if not is_valid_row(row, patterns)
        ]


def main() -> None:
    """Проверяет CSV и записывает результат для автоматической проверки."""
    invalid = find_invalid_rows(CSV_PATH)
    checksum = calculate_checksum(invalid)
    serialize_result(VARIANT, checksum)
    print(f"Строк с ошибками: {len(invalid)}")
    print(f"Контрольная сумма: {checksum}")


if __name__ == "__main__":
    main()

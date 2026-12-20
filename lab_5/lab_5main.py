import csv
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List

COLUMN_PATTERNS = {
    "email":       r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$",
    "height":      r"^[0-2]\.\d{2}$",
    "snils":       r"^\d{11}$",
    "passport":    r"^\d{2} \d{2} \d{6}$",
    "occupation":  r"^[А-Яа-яЁёA-Za-z]+(?:[ -][А-Яа-яЁёA-Za-z]+)*$",
    "longitude":   r"^-?(?:180(?:\.\d+)?|(?:1[0-7]\d|\d{1,2})(?:\.\d+)?)$",
    "hex_color":   r"^#[0-9a-fA-F]{6}$",
    "issn":        r"^\d{4}-\d{4}$",
    "locale_code": r"^[a-z]{2}(?:-[a-z]{2})?$",
    "time":        r"^(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d\.\d{6}$",
}

BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "83.csv"
RESULT_FILE = BASE_DIR / "result.json"
LOG_FILE = BASE_DIR / "app.log"
VARIANT = "83"

logger = logging.getLogger("csv_validator")


def setup_logging(log_path: Path) -> None:
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler.setFormatter(console_format)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_format = logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_format)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    logger.info("Логирование настроено. Файл логов: %s", log_path)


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


def read_rows(file_path: Path) -> List[Dict[str, str]]:
    logger.info("Чтение файла: %s", file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Не найден файл {file_path}")

    raw = file_path.read_bytes()
    enc = detect_encoding(raw)
    text = raw.decode(enc)
    first_line = text.splitlines()[0] if text else ""
    delimiter = ";" if ";" in first_line else ","
    logger.debug("Кодировка: %s, разделитель: %r", enc, delimiter)

    reader = csv.DictReader(text.splitlines(), delimiter=delimiter)
    rows = list(reader)
    logger.info("Загружено строк: %d", len(rows))
    return rows


def validate_row(row: Dict[str, str]) -> List[str]:
    errors = []
    for col, value in row.items():
        if col is None or value is None:
            continue
        pattern = COLUMN_PATTERNS.get(col.strip().lower())
        if pattern is None:
            continue
        if not re.fullmatch(pattern, value.strip()):
            errors.append(col.strip().lower())
    return errors


def validate_data(rows: List[Dict[str, str]]) -> List[int]:
    logger.info("Начало валидации %d строк", len(rows))
    invalid_indices = []
    for idx, row in enumerate(rows):
        errors = validate_row(row)
        if errors:
            invalid_indices.append(idx)
            logger.debug("Строка %d невалидна: %s", idx, errors)
    logger.info("Валидация завершена. Невалидных строк: %d", len(invalid_indices))
    return invalid_indices


def calculate_checksum(invalid_rows: List[int]) -> str:
    data = ",".join(str(i) for i in sorted(invalid_rows)).encode("utf-8")
    checksum = hashlib.md5(data).hexdigest()
    logger.debug("Контрольная сумма: %s", checksum)
    return checksum


def save_result(result: Dict[str, Any], output_path: Path) -> None:
    logger.info("Сохранение результата в %s", output_path)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    logger.info("Результат успешно сохранён")


def main() -> None:
    setup_logging(LOG_FILE)
    try:
        rows = read_rows(CSV_FILE)
        invalid = validate_data(rows)
        checksum = calculate_checksum(invalid)
        result = {"variant": VARIANT, "checksum": checksum}
        save_result(result, RESULT_FILE)
        logger.info("Работа программы завершена успешно")
    except FileNotFoundError:
        logger.exception("Файл не найден")
    except Exception:
        logger.exception("Непредвиденная ошибка")
        raise


if __name__ == "__main__":
    main()

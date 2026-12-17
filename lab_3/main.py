"""Точка входа: валидация csv-файла и расчёт контрольной суммы."""
import json
from pathlib import Path

from checksum import calculate_checksum
from validator import count_invalid_by_field, find_invalid_rows, read_rows

VARIANT = 26
CSV_PATH = Path(__file__).with_name("26.csv")
RESULT_PATH = Path(__file__).with_name("result.json")


def save_result(variant: int, checksum: str) -> None:
    """Записывает номер варианта и контрольную сумму в result.json."""
    with open(RESULT_PATH, "w", encoding="utf-8") as file:
        json.dump({"variant": str(variant), "checksum": checksum}, file,
                  indent=2)


def main() -> None:
    rows = read_rows(CSV_PATH)
    print("Невалидных по полям:", count_invalid_by_field(rows))
    invalid = find_invalid_rows(rows)
    print("Невалидных строк:", len(invalid))
    checksum = calculate_checksum(invalid)
    print("Контрольная сумма:", checksum)
    save_result(VARIANT, checksum)


if __name__ == "__main__":
    main()

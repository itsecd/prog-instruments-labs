import csv
import json
import os
import re

from checksum import calculate_checksum


def validate_cell(value: str, pattern: re.Pattern) -> bool:
    return bool(pattern.fullmatch(value.strip()))


def validate_row(row: list[str], patterns: list[re.Pattern]) -> bool:
    for i, (cell, pattern) in enumerate(zip(row, patterns)):
        if not validate_cell(cell, pattern):
            return False
    return True


def process_csv(filepath: str, patterns: list[re.Pattern], variant: int) -> None:
    invalid_rows = []

    with open(filepath, mode="r", encoding="utf-16") as file:
        reader = csv.reader(file, delimiter=";")

        next(reader, None)

        for row_index, row in enumerate(reader):
            # На случай, если в строке меньше 10 элементов
            if len(row) != len(patterns):
                invalid_rows.append(row_index)
                continue

            if not validate_row(row, patterns):
                invalid_rows.append(row_index)

    print(f"Всего строк проверено: {row_index + 1}")
    print(f"Найдено невалидных строк: {len(invalid_rows)}")

    checksum_value = calculate_checksum(invalid_rows)
    print(f"Контрольная сумма: {checksum_value}")

    result_data = {"variant": variant, "checksum": checksum_value}

    with open("result.json", mode="w", encoding="utf-8") as json_file:
        json.dump(result_data, json_file, indent=2)

    print("Результат сохранен в result.json")


def main() -> None:
    VARIANT_NUMBER = 94

    REGEX_STRINGS = [
        # 1. telephone (Формат: +7-(XXX)-XXX-XX-XX)
        r"^\+7-\(\d{3}\)-\d{3}-\d{2}-\d{2}$",
        # 2. http_status_message (Добавлены дефис и апостроф для статусов типа "Multi-Status" или "I'm a teapot")
        r"^[1-5]\d{2} [A-Za-z\s\-']+$",
        # 3. inn (Ровно 12 цифр)
        r"^\d{12}$",
        # 4. identifier (Формат: XX-XX/XX)
        r"^\d{2}-\d{2}/\d{2}$",
        # 5. ip_v4 (Строгий формат IPv4)
        r"^(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)$",
        # 6. latitude (ИСПРАВЛЕНО: от 1 до 6 знаков после запятой, так как в данных есть 5-значные)
        r"^-?(?:90\.0{1,6}|[1-8]?\d\.\d{1,6})$",
        # 7. blood_type (Разрешены плюс и минус, включая специфический символ U+2212)
        r"^(A|B|AB|O)[+\-−]$",
        # 8. isbn (Разрешена буква X в конце для некоторых старых ISBN)
        r"^(\d+-)+[\dX]$",
        # 9. uuid (Стандартный UUID)
        r"^[a-fA-F0-9]{8}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{12}$",
        # 10. date (Формат: YYYY-MM-DD)
        r"^\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])$",
    ]

    patterns = [re.compile(pattern) for pattern in REGEX_STRINGS]

    csv_filepath = "data.csv"

    if not os.path.exists(csv_filepath):
        print(
            f"Ошибка: Файл {csv_filepath} не найден. Скачайте его и положите в папку lab_3."
        )
        return

    process_csv(csv_filepath, patterns, VARIANT_NUMBER)


if __name__ == "__main__":
    main()

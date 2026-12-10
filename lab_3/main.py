import csv
import re
from collections import Counter
from checksum import calculate_checksum, serialize_result
# for commit attempt 10
PATTERNS = {
    "telephone": re.compile(r"^\+7-\(\d{3}\)-\d{3}-\d{2}-\d{2}$"),
    "height": re.compile(r"^\d\.\d{2}$"),
    "snils": re.compile(r"^\d{11}$"),
    "identifier": re.compile(r"^\d{2}-\d{2}/\d{2}$"),
    "occupation": re.compile(r"^(?=.*[А-Яа-яA-Za-z])[А-Яа-яA-Za-z\s\-]+$"),
    "longitude": re.compile(r"^-?\d{1,3}\.\d{1,6}$"),
    "blood_type": re.compile(r"^(A|B|AB|O)[\+\−]$"),
    "issn": re.compile(r"^\d{4}-\d{4}$"),
    "locale_code": re.compile(r"^[a-z]{2}(-[a-z]{2})?$"),
    "date": re.compile(r"^\d{4}-\d{2}-\d{2}$")
}

def main():
    csv_filename = "52.csv"
    invalid_rows = []
    column_errors = Counter()

    with open(csv_filename, mode='r', encoding='utf-16') as f:
        reader = csv.reader(f, delimiter=';')
        headers = next(reader)
        headers = [h.strip('"') for h in headers]
        
        for row_index, row in enumerate(reader):
            cleaned_row = [val.strip('"') for val in row]
            row_is_valid = True
            
            for i, header in enumerate(headers):
                value = cleaned_row[i]
                pattern = PATTERNS.get(header)
                
                if pattern and not pattern.match(value):
                    column_errors[header] += 1
                    row_is_valid = False
            
            if not row_is_valid:
                invalid_rows.append(row_index)
                
    print(f"Всего невалидных строк: {len(invalid_rows)}")
    print("\n--- Статистика ошибок по столбцам ---")
    for col, count in column_errors.items():
        print(f"{col}: {count} ошибок")

    if len(invalid_rows) == 1000:
        print("\n--- УСПЕХ! Найдено ровно 1000 строк. Считаем контрольную сумму... ---")
        checksum = calculate_checksum(invalid_rows)
        print(f"Контрольная сумма: {checksum}")
        
        # Вызываем функцию сериализации из checksum.py
        variant_number = 52
        serialize_result(variant_number, checksum)
        
        print("Результат записан в result.json через функцию serialize_result")
    else:
        print(f"\nВнимание: найдено {len(invalid_rows)} строк вместо 1000. Проверьте регулярки!")

if __name__ == "__main__":
    main()
import csv
import re
import sys
from pathlib import Path

PATTERNS = {
    "surname": re.compile(r"^[А-ЯЁ][а-яё-]{1,39}$"),
    "name": re.compile(r"^[А-ЯЁ][а-яё-]{1,39}$"),
    "gender": re.compile(r"^(Мужской|Женский)$"),
    "birth_date": re.compile(r"^(?:0[1-9]|[12]d|3[01]).(?:0[1-9]|1[0-2]).d{4}$"),
    "phone": re.compile(r"^(?:+7|8) ?(?d{3})?[ -]?d{3}[ -]?d{2}[ -]?d{2}$"),
    "city": re.compile(r"^[А-ЯЁ][А-Яа-яЁё -]{1,59}$"),
    "email": re.compile(r"^[w.+-]+@[w-]+(?:.[w-]+)+$"),
    "record_number": re.compile(r"^d+$"),
    "postcode": re.compile(r"^d{6}$"),
    "department": re.compile(r"^[А-Яа-яЁёA-Za-z][А-Яа-яЁёA-Za-z -]{1,49}$"),
}

def valid(record: dict[str, str]) -> bool:
    return all(PATTERNS[key].fullmatch(record.get(key, "")) for key in PATTERNS)

def parse(lines: list[str]) -> list[dict[str, str]]:
    aliases = {"Фамилия":"surname","Имя":"name","Пол":"gender","Дата рождения":"birth_date",
               "Номер телефона или email":"phone","Город":"city","Email":"email",
               "Номер":"record_number","Индекс":"postcode","Отдел":"department"}
    records, current = [], {}
    for line in lines:
        if not line.strip():
            if current: records.append(current); current = {}
        elif ":" in line:
            key, value = line.split(":", 1)
            if key.strip() in aliases: current[aliases[key.strip()]] = value.strip()
    if current: records.append(current)
    return records

def convert(source: Path, destination: Path) -> int:
    records = [r for r in parse(source.read_text(encoding="utf-8").splitlines()) if valid(r)]
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(PATTERNS))
        writer.writeheader(); writer.writerows(records)
    return len(records)

if __name__ == "__main__":
    print(convert(Path(sys.argv[1]), Path(sys.argv[2])))

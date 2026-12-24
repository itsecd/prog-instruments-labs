"""Parse and validate text-based profile records."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

EMAIL = r"[A-Za-z0-9]+(?:[._%+-][A-Za-z0-9]+)*@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}"
PHONE = r"(?:\+7|8)[ -]?\(?\d{3}\)?[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}"

PATTERNS: dict[str, re.Pattern[str]] = {
    "surname": re.compile(r"[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)*"),
    "name": re.compile(r"[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)*"),
    "gender": re.compile(r"(?:Мужской|Женский)"),
    "birth_date": re.compile(r"(?:0[1-9]|[12]\d|3[01])\.(?:0[1-9]|1[0-2])\.\d{4}"),
    "phone": re.compile(rf"(?:{PHONE}|{EMAIL})"),
    "city": re.compile(r"[А-ЯЁ][А-Яа-яЁё]*(?:[ -][А-ЯЁ][А-Яа-яЁё]*)*"),
    "email": re.compile(EMAIL),
    "record_number": re.compile(r"\d+"),
    "postcode": re.compile(r"\d{6}"),
    "department": re.compile(r"[А-Яа-яЁёA-Za-z]+(?:[ -][А-Яа-яЁёA-Za-z]+)*"),
}

ALIASES = {
    "Фамилия": "surname",
    "Имя": "name",
    "Пол": "gender",
    "Дата рождения": "birth_date",
    "Номер телефона или email": "phone",
    "Город": "city",
    "Email": "email",
    "Номер": "record_number",
    "Индекс": "postcode",
    "Отдел": "department",
}


def valid(record: dict[str, str]) -> bool:
    return all(PATTERNS[key].fullmatch(record.get(key, "")) is not None for key in PATTERNS)


def parse(lines: list[str]) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for line in lines:
        if not line.strip():
            if current:
                records.append(current)
                current = {}
            continue
        if ":" not in line:
            continue
        label, value = line.split(":", 1)
        key = ALIASES.get(label.strip())
        if key is not None:
            current[key] = value.strip()
    if current:
        records.append(current)
    return records


def convert(source: Path, destination: Path) -> int:
    records = [record for record in parse(source.read_text(encoding="utf-8").splitlines()) if valid(record)]
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(PATTERNS))
        writer.writeheader()
        writer.writerows(records)
    return len(records)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate profile records and write valid records to CSV.")
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(convert(args.source, args.destination))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

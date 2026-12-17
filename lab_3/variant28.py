"""Проверка 28.csv и расчёт контрольной суммы для лабораторной №3."""

import argparse
import csv
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from checksum import calculate_checksum

VARIANT = 28
RULES = {
    "telephone": re.compile(r"\+7-\([0-9]{3}\)-[0-9]{3}-[0-9]{2}-[0-9]{2}"),
    "height": re.compile(r"[0-2]\.[0-9]{2}"),
    "snils": re.compile(r"[0-9]{11}"),
    "identifier": re.compile(r"[0-9]{2}-[0-9]{2}/[0-9]{2}"),
    "occupation": re.compile(r"[А-Яа-яЁёA-Za-z]+(?:[ -][А-Яа-яЁёA-Za-z]+)*"),
    "longitude": re.compile(
        r"-?(?:(?:[0-9]|[1-9][0-9]|1[0-7][0-9])(?:\.[0-9]+)?|180(?:\.0+)?)"
    ),
    "blood_type": re.compile(r"(?:AB|A|B|O)[+\u2212]"),
    "issn": re.compile(r"[0-9]{4}-[0-9]{4}"),
    "locale_code": re.compile(r"[a-z]{2}(?:-[a-z]{2})?"),
    "date": re.compile(r"[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])"),
}


def valid(name: str, value: str) -> bool:
    if not RULES[name].fullmatch(value):
        return False
    if name == "date":
        try:
            date.fromisoformat(value)
        except ValueError:
            return False
    if name == "height":
        return value != "0.00"
    return True


@dataclass
class Report:
    total: int = 0
    errors: dict[int, list[str]] = field(default_factory=dict)
    counts: Counter[str] = field(default_factory=Counter)

    def check(self, row: dict[str, str]) -> None:
        # Нумерация с нуля, заголовок не входит в число записей.
        number = self.total
        self.total += 1
        fields = [name for name in RULES if not valid(name, row[name])]
        if fields:
            self.errors[number] = fields
            self.counts.update(fields)

    def checksum(self) -> str:
        return calculate_checksum(list(self.errors))

    def show(self) -> None:
        print(f"Всего записей: {self.total}")
        print(f"Строк с ошибками: {len(self.errors)}")
        for name in RULES:
            print(f"{name}: {self.counts[name]}")
        print(f"Контрольная сумма: {self.checksum()}")

    def save_details(self, path: Path) -> None:
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter=";")
            writer.writerow(["index", "fields"])
            for index, fields in self.errors.items():
                writer.writerow([index, ",".join(fields)])

    def save_result(self, path: Path) -> None:
        result = {"variant": str(VARIANT), "checksum": self.checksum()}
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def inspect_file(path: Path) -> Report:
    report = Report()
    with path.open(encoding="utf-16", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=";", strict=True)
        headers = reader.fieldnames or []
        if set(headers) != set(RULES) or len(headers) != len(RULES):
            raise ValueError("Ожидаются десять полей варианта 28")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Неверное число полей в строке {reader.line_num}")
            report.check(row)
    return report


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="Путь к исходному 28.csv")
    cli.add_argument("--details", type=Path, help="Новый CSV с номерами строк и полями")
    cli.add_argument("--write", action="store_true", help="Обновить result.json")
    args = cli.parse_args()
    try:
        report = inspect_file(args.source)
        report.show()
        if args.details:
            report.save_details(args.details)
        if args.write:
            if report.total != 10000:
                raise ValueError("Для записи результата нужен полный файл варианта")
            report.save_result(Path(__file__).with_name("result.json"))
    except (OSError, ValueError, csv.Error) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()

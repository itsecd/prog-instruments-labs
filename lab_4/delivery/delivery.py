"""Расчёт доставки посылок"""

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from dataclasses import field as data_field
from pathlib import Path
from typing import Any

Row = dict[str, Any]
EXAMPLE: list[Row] = [
    {"zone": "city", "grams": 1001, "express": 1},
    {"zone": "region", "grams": 500, "express": 0},
]


def read_rows(path: Path | None) -> list[Row]:
    if path is None:
        return EXAMPLE
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() == ".csv":
            reader = csv.DictReader(stream, strict=True)
            keys = reader.fieldnames
            if not keys or len(set(keys)) != len(keys):
                raise ValueError("Нужны уникальные заголовки CSV")
            rows = list(reader)
        elif path.suffix.lower() == ".json":
            rows = json.load(stream)
        else:
            raise ValueError("Ожидается CSV или JSON")
    if not isinstance(rows, list):
        raise ValueError("Ожидается массив объектов")
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict) or None in row:
            raise ValueError(f"Некорректная запись {number}")
    return rows


def field(row: Row, key: str) -> str:
    value = row.get(key)
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        raise ValueError(f"Отсутствует или неверно поле {key}")
    result = str(value).strip()
    if not result:
        raise ValueError(f"Пустое поле {key}")
    return result


def integer(row: Row, key: str, minimum: int = 0) -> int:
    number = int(field(row, key))
    if number < minimum:
        raise ValueError(f"{key} должно быть не меньше {minimum}")
    return number


RATES = {"city": (100, 30), "region": (250, 60)}


def price(zone: str, grams: int, express: int) -> int:
    if zone not in RATES:
        raise ValueError("Неизвестная зона")
    if express not in (0, 1):
        raise ValueError("Неверная срочность")
    base, per_kg = RATES[zone]
    kilograms = (grams + 999) // 1000
    return base + per_kg * kilograms + 150 * express


def analyze(rows: list[Row]) -> list[Row]:
    result = []
    for row in rows:
        zone = field(row, "zone")
        grams = integer(row, "grams", 1)
        express = integer(row, "express")
        total = price(zone, grams, express)
        result.append({"zone": zone, "grams": grams, "rubles": total})
    return result


@dataclass
class ColumnStats:
    filled: int = 0
    values: set[str] = data_field(default_factory=set)
    max_length: int = 0

    def add(self, value: Any) -> None:
        text = "" if value is None else str(value).strip()
        if text:
            self.filled += 1
            self.values.add(text)
            self.max_length = max(self.max_length, len(text))

    def summary(self, name: str, total: int) -> Row:
        return {
            "column": name,
            "filled": self.filled,
            "missing": total - self.filled,
            "distinct": len(self.values),
            "max_length": self.max_length,
        }


def describe(rows: list[Row]) -> list[Row]:
    """Собрать статистику за один проход по имеющимся полям."""
    stats: dict[str, ColumnStats] = {}
    for row in rows:
        for name, value in row.items():
            if name not in stats:
                stats[name] = ColumnStats()
            stats[name].add(value)
    return [stats[name].summary(name, len(rows)) for name in sorted(stats)]


def column_names(rows: list[Row]) -> list[str]:
    """Сохранить порядок первого появления полей для таблицы и CSV."""
    return list(dict.fromkeys(key for row in rows for key in row))


def format_line(values: list[str], widths: list[int]) -> str:
    cells = (value.ljust(width) for value, width in zip(values, widths, strict=True))
    return " | ".join(cells).rstrip()


def render_table(rows: list[Row]) -> str:
    if not rows:
        return "Нет результатов"
    headers = column_names(rows)
    cells = [[str(row.get(key, "")) for key in headers] for row in rows]
    widths = [max(map(len, column)) for column in zip(headers, *cells, strict=True)]
    separator = "-+-".join("-" * width for width in widths)
    lines = [format_line(headers, widths), separator]
    lines.extend(format_line(row, widths) for row in cells)
    return "\n".join(lines)


def render(rows: list[Row], style: str) -> str:
    if style == "json":
        return json.dumps(rows, ensure_ascii=False, indent=2)
    return render_table(rows)


def save_report(path: Path, rows: list[Row]) -> None:
    suffix = path.suffix.lower()
    if suffix not in {".csv", ".json", ".txt"}:
        raise ValueError("Выберите .csv, .json или .txt")
    with path.open("x", encoding="utf-8", newline="") as stream:
        if suffix == ".csv":
            keys = column_names(rows)
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        else:
            style = "json" if suffix == ".json" else "table"
            stream.write(render(rows, style) + "\n")


def select(rows: list[Row], query: str, limit: int | None) -> list[Row]:
    if limit is not None and limit < 1:
        raise ValueError("Лимит должен быть положительным")
    if query:
        needle = query.casefold()
        rows = [
            row
            for row in rows
            if any(needle in str(value).casefold() for value in row.values())
        ]
    return rows[:limit]


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", nargs="?", type=Path, help="CSV или JSON")
    cli.add_argument("-o", "--output", type=Path, help="Новый файл отчёта")
    cli.add_argument("--json", action="store_true", help="Вывести JSON")
    cli.add_argument("--find", default="", help="Поиск по результатам")
    cli.add_argument("--limit", type=int, help="Максимум строк отчёта")
    cli.add_argument("--sample", action="store_true", help="Показать пример входа")
    cli.add_argument("--describe", action="store_true", help="Статистика входных полей")
    return cli


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.sample:
            rows = EXAMPLE
        else:
            source = read_rows(args.source)
            report = describe(source) if args.describe else analyze(source)
            rows = select(report, args.find, args.limit)
        if args.output:
            save_report(args.output, rows)
        else:
            style = "json" if args.json or args.sample else "table"
            print(render(rows, style))
    except (ValueError, OSError, csv.Error) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

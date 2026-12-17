"""Валидатор заявок техподдержки"""

import argparse
import csv
import json
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any

Row = dict[str, Any]
EXAMPLE: list[Row] = [
    {
        "id": "IT-1234",
        "date": "2026-02-28",
        "email": "help@example.org",
        "phone": "+79991234567",
        "device": "PC-123",
        "version": "1.2.0",
        "priority": "P2",
        "time": "13:10",
        "office": "A-203",
        "tag": "#printer",
    },
    {
        "id": "IT-1234",
        "date": "2026-02-31",
        "email": "broken",
        "phone": "+79991234567",
        "device": "PC-123",
        "version": "1.2.0",
        "priority": "P2",
        "time": "13:10",
        "office": "A-203",
        "tag": "#printer",
    },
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


RULES = {
    "id": r"[A-Z]{2,5}-[1-9][0-9]{3,7}",
    "date": r"20[0-9]{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])",
    "email": r"[\w+-]+(?:\.[\w+-]+)*@(?:[\w-]+\.)+[a-zA-Z]{2,24}",
    "phone": r"\+7[0-9]{10}",
    "device": r"(?:PC|NB|PR)-[0-9]{3,6}",
    "version": r"(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2}",
    "priority": r"P[1-4]",
    "time": r"(?:[01]\d|2[0-3]):[0-5]\d",
    "office": r"[A-D]-[1-9][0-9]{2}",
    "tag": r"#[a-z][a-z0-9_]{1,24}",
}


def analyze(rows: list[Row]) -> list[Row]:
    seen = set()
    result = []
    for index, row in enumerate(rows, 1):
        errors = [
            key
            for key, pattern in RULES.items()
            if not re.fullmatch(pattern, str(row.get(key, "")), re.ASCII)
        ]
        if "date" not in errors:
            try:
                date.fromisoformat(row["date"])
            except ValueError:
                errors.append("date")
        code = str(row.get("id", ""))
        if code in seen:
            errors.append("duplicate")
        seen.add(code)
        result.append(dict(record=index, valid=not errors, errors=", ".join(errors)))
    return result


def describe(rows: list[Row]) -> list[Row]:
    """Проверить заполненность столбцов до обработки данных."""
    columns = sorted({key for row in rows for key in row})
    summary = []
    for key in columns:
        missing = 0
        unique: set[str] = set()
        longest = 0
        for row in rows:
            value = row.get(key)
            if value is None or not str(value).strip():
                missing += 1
                continue
            text = str(value).strip()
            unique.add(text)
            longest = max(longest, len(text))
        summary.append(
            dict(
                column=key,
                filled=len(rows) - missing,
                missing=missing,
                distinct=len(unique),
                max_length=longest,
            )
        )
    return summary


def render(rows: list[Row], style: str) -> str:
    if style == "json":
        return json.dumps(rows, ensure_ascii=False, indent=2)
    if not rows:
        return "Нет результатов"
    columns = list(dict.fromkeys(key for row in rows for key in row))
    cells = [[str(row.get(k, "")) for k in columns] for row in rows]
    widths = [
        max(len(name), *(len(line[i]) for line in cells))
        for i, name in enumerate(columns)
    ]

    def line_text(values: list[str]) -> str:
        return " | ".join(
            value.ljust(width) for value, width in zip(values, widths, strict=True)
        ).rstrip()

    lines = [line_text(columns), "-+-".join("-" * w for w in widths)]
    lines.extend(line_text(line) for line in cells)
    return "\n".join(lines)


def save_report(path: Path, rows: list[Row]) -> None:
    suffix = path.suffix.lower()
    if suffix not in {".csv", ".json", ".txt"}:
        raise ValueError("Выберите .csv, .json или .txt")
    with path.open("x", encoding="utf-8", newline="") as stream:
        if suffix == ".csv":
            keys = list(dict.fromkeys(k for row in rows for k in row))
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

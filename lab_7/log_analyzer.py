"""Анализ текстовых логов веб-сервера и поиск по ним."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

LogRecord = dict[str, Any]

DEMO_RECORDS: list[LogRecord] = [
    {"method": "GET", "path": "/index.html", "ip": "10.0.0.1", "query": "index"},
    {"method": "POST", "path": "/api/login", "ip": "10.0.0.2", "query": "login"},
]

WORD_PATTERN = re.compile(r"[A-Za-z0-9_./-]+")


def load_records(file_path: Path | None) -> list[LogRecord]:
    if file_path is None:
        return DEMO_RECORDS

    with file_path.open(encoding="utf-8-sig", newline="") as fh:
        suffix = file_path.suffix.lower()
        if suffix == ".csv":
            reader = csv.DictReader(fh, strict=True)
            headers = reader.fieldnames
            if not headers or len(set(headers)) != len(headers):
                raise ValueError("CSV должен содержать уникальные заголовки")
            records = list(reader)
        elif suffix == ".json":
            records = json.load(fh)
        else:
            raise ValueError("Поддерживаются только CSV и JSON")

    if not isinstance(records, list):
        raise ValueError("Ожидается массив объектов")

    for idx, rec in enumerate(records, 1):
        if not isinstance(rec, dict) or None in rec:
            raise ValueError(f"Некорректная запись №{idx}")

    return records


def get_text_field(record: LogRecord, name: str) -> str:
    raw = record.get(name)
    if not isinstance(raw, (str, int)) or isinstance(raw, bool):
        raise ValueError(f"Поле {name} отсутствует или имеет неверный тип")
    value = str(raw).strip()
    if not value:
        raise ValueError(f"Поле {name} пустое")
    return value


def tokenize(text: str) -> set[str]:
    return set(WORD_PATTERN.findall(text.casefold()))


def baseline_report(records: list[LogRecord]) -> list[LogRecord]:
    """
    Наивная версия: для каждого уникального запроса заново токенизирует
    текст всех записей. Именно она является узким местом при профайлинге.
    """
    queries = sorted({get_text_field(r, "query").casefold() for r in records})
    result: list[LogRecord] = []
    for q in queries:
        hits = sum(q in tokenize(get_text_field(r, "path")) for r in records)
        result.append({"query": q, "matches": hits})
    return result


def build_report(records: list[LogRecord]) -> list[LogRecord]:
    """
    Оптимизированная версия: однократный проход по записям,
    накопление счётчика токенов и сбор запросов.
    """
    token_counts: Counter[str] = Counter()
    queries: set[str] = set()

    for record in records:
        token_counts.update(tokenize(get_text_field(record, "path")))
        queries.add(get_text_field(record, "query").casefold())

    return [
        {"query": q, "matches": token_counts[q]}
        for q in sorted(queries)
    ]


def field_statistics(records: list[LogRecord]) -> list[LogRecord]:
    """Статистика по столбцам входных данных."""
    columns = sorted({key for r in records for key in r})
    stats: list[LogRecord] = []

    for column in columns:
        empty = 0
        unique: set[str] = set()
        max_len = 0

        for record in records:
            val = record.get(column)
            if val is None or not str(val).strip():
                empty += 1
                continue
            text = str(val).strip()
            unique.add(text)
            max_len = max(max_len, len(text))

        stats.append({
            "column": column,
            "filled": len(records) - empty,
            "empty": empty,
            "distinct": len(unique),
            "max_length": max_len,
        })

    return stats


def format_output(rows: list[LogRecord], fmt: str) -> str:
    if fmt == "json":
        return json.dumps(rows, ensure_ascii=False, indent=2)

    if not rows:
        return "Нет данных для отображения"

    columns = list(dict.fromkeys(k for row in rows for k in row))
    matrix = [[str(row.get(col, "")) for col in columns] for row in rows]
    widths = [
        max(len(col), *(len(row[i]) for row in matrix))
        for i, col in enumerate(columns)
    ]

    def make_line(values: list[str]) -> str:
        return " | ".join(
            v.ljust(w) for v, w in zip(values, widths, strict=True)
        ).rstrip()

    lines = [make_line(columns), "-+-".join("-" * w for w in widths)]
    lines.extend(make_line(row) for row in matrix)
    return "\n".join(lines)


def write_report(output_path: Path, rows: list[LogRecord]) -> None:
    suffix = output_path.suffix.lower()
    if suffix not in {".csv", ".json", ".txt"}:
        raise ValueError("Расширение должно быть .csv, .json или .txt")

    with output_path.open("x", encoding="utf-8", newline="") as fh:
        if suffix == ".csv":
            cols = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(fh, fieldnames=cols)
            writer.writeheader()
            writer.writerows(rows)
        else:
            fmt = "json" if suffix == ".json" else "table"
            fh.write(format_output(rows, fmt) + "\n")


def filter_rows(rows: list[LogRecord], substring: str, limit: int | None) -> list[LogRecord]:
    if limit is not None and limit < 1:
        raise ValueError("Лимит должен быть положительным")

    if substring:
        needle = substring.casefold()
        rows = [
            row for row in rows
            if any(needle in str(v).casefold() for v in row.values())
        ]

    return rows[:limit]


def build_cli() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", nargs="?", type=Path, help="CSV или JSON файл")
    cli.add_argument("-o", "--output", type=Path, help="Файл для сохранения отчёта")
    cli.add_argument("--json", action="store_true", help="Вывод в JSON")
    cli.add_argument("--find", default="", help="Фильтр по подстроке")
    cli.add_argument("--limit", type=int, help="Ограничение числа строк отчёта")
    cli.add_argument("--demo", action="store_true", help="Использовать демо-данные")
    cli.add_argument("--stats", action="store_true", help="Статистика по полям")
    return cli


def main(argv: list[str] | None = None) -> int:
    args = build_cli().parse_args(argv)
    try:
        if args.demo:
            records = DEMO_RECORDS
            rows = build_report(records)
        else:
            records = load_records(args.source)
            rows = field_statistics(records) if args.stats else build_report(records)

        rows = filter_rows(rows, args.find, args.limit)

        if args.output:
            write_report(args.output, rows)
        else:
            fmt = "json" if (args.json or args.demo) else "table"
            print(format_output(rows, fmt))

    except (ValueError, OSError, csv.Error) as err:
        print(f"Ошибка: {err}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
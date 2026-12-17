"""Read Russian name records and write a sorted list of initials."""

import argparse
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

NAME = re.compile(r"[А-ЯЁ][а-яё]+")
SURNAME_FIELD = re.compile(r"Фамилия:\s*(.+)")
FIRST_FIELD = re.compile(r"Имя:\s*(.+)")
OUTPUT = Path("lab1_var21_output.txt")


def is_valid_name(value: str) -> bool:
    return NAME.fullmatch(value) is not None


def initials(lines: Iterable[str]) -> Iterator[str]:
    """Consume one surname/name pair at a time, keeping duplicate records."""
    surname = first = None
    for raw in lines:
        line = raw.strip()
        if match := SURNAME_FIELD.match(line):
            surname = match[1]
            continue
        if match := FIRST_FIELD.match(line):
            first = match[1]
        if surname and first:
            if is_valid_name(surname) and is_valid_name(first):
                yield f"{surname} {first[0]}."
            surname = first = None


def read_names(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as source:
        return sorted(initials(source))


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 1 Variant 21")
    parser.add_argument("filename", type=Path, help="Input file name")
    try:
        records = read_names(parser.parse_args().filename)
    except FileNotFoundError:
        print("Файл не найден")
        return
    report = "".join(f"{line}\n" for line in records)
    OUTPUT.write_text(report, encoding="utf-8")
    print(f"Найдено корректных записей: {len(records)}")
    print(report, end="")


if __name__ == "__main__":
    main()

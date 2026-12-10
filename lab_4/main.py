"""Проверка анкет на корректность номеров телефонов (точка входа)."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from processor import process_profiles
from report import print_statistics


def build_argument_parser() -> argparse.ArgumentParser:
    """Создаёт парсер аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Проверка анкет на корректность номеров телефонов"
    )
    parser.add_argument(
        "input_file", type=Path, help="Путь к входному файлу с анкетами"
    )
    parser.add_argument("output_file", type=Path, help="Путь к выходному файлу")
    return parser


def run(input_file: Path, output_file: Path) -> int:
    """Запускает обработку и возвращает код завершения программы."""
    try:
        print(f"Чтение файла: {input_file}")
        stats = process_profiles(input_file, output_file)
        print_statistics(stats, output_file)
    except FileNotFoundError as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"Ошибка ввода-вывода: {error}", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Основная функция программы."""
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    input_file: Path = args.input_file
    output_file: Path = args.output_file

    if input_file.resolve() == output_file.resolve():
        parser.error("входной и выходной файлы должны различаться")

    return run(input_file, output_file)


if __name__ == "__main__":
    sys.exit(main())

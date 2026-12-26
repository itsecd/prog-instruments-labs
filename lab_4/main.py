import argparse
import sys
from pathlib import Path

if __package__:
    from .io_utils import check_paths, read_file, write_file
    from .processing import filter_forms, split_forms
else:
    from io_utils import check_paths, read_file, write_file
    from processing import filter_forms, split_forms


def parse_args() -> argparse.Namespace:
    """Парсинг аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Отбор анкет с женскими именами на букву А."
    )
    parser.add_argument(
        "input_file",
        type=Path,
        help="Путь к входному файлу с анкетами",
    )
    parser.add_argument(
        "output_file",
        type=Path,
        help="Путь для сохранения результата",
    )

    return parser.parse_args()


def process_file(input_file: str | Path, output_file: str | Path) -> int:
    """Обработка файла и подсчет количества подходящих анкет."""
    check_paths(input_file, output_file)

    content = read_file(input_file)
    forms = split_forms(content)
    valid_forms = filter_forms(forms)

    write_file(output_file, valid_forms)
    return len(valid_forms)


def main() -> None:
    """Основная логика программы."""
    args = parse_args()

    try:
        count = process_file(args.input_file, args.output_file)
        print("Количество подходящих анкет:", count)
    except (OSError, ValueError) as e:
        print("Ошибка:", e, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

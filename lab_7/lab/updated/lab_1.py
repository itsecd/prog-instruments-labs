import argparse
import re
from itertools import islice
from pathlib import Path
from typing import TextIO

BATCH_LINES = 8192
BUFFER_SIZE = 1024 * 1024

PATTERN = re.compile(
    r'Фамилия:[ \t]([А-Я][а-я]+)[ \t]Имя:[ \t]([А-Я])'
)


def parse_arguments() -> argparse.Namespace:
    """Обработка аргументов командной строки."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        'filename',
        type=str,
        help='Имя исходного файла'
    )

    parser.add_argument(
        '-o', '--output',
        type=str,
        default=None,
        help='Имя выходного файла'
    )

    return parser.parse_args()


def open_file(filename: str) -> TextIO:
    """Открытие файла с буферизированным чтением."""
    try:
        return open(
            filename,
            'r',
            encoding='utf-8',
            buffering=BUFFER_SIZE
        )
    except FileNotFoundError:
        print(f"Ошибка: файл {filename} не найден")
        raise SystemExit(1)
    except OSError as e:
        print(f"Ошибка при чтении файла: {e}")
        raise SystemExit(1)


def extract_surnames(file: TextIO) -> list[str]:
    """Пакетное извлечение фамилий и инициалов."""
    surnames = []

    while True:
        batch = ''.join(islice(file, BATCH_LINES))

        if not batch:
            break

        matches = PATTERN.findall(batch)

        surnames.extend([
            f"{surname} {initial}.\n"
            for surname, initial in matches
        ])

        del matches, batch

    return surnames


def save_surnames_in_file(name: str, surnames: list[str]) -> int:
    """Запись результата с использованием writelines()."""
    try:
        with open(
            name,
            'w',
            encoding='utf-8',
            buffering=BUFFER_SIZE
        ) as file:
            file.writelines(surnames)

        print(f"Файл {name} успешно создан/перезаписан")
        return 0

    except OSError as e:
        print(f"Ошибка при сохранении файла: {e}")
        raise SystemExit(1)


def main():
    args = parse_arguments()

    output_filename = args.output

    if output_filename is None:
        output_filename = input(
            'Введите имя выходного файла: '
        ).strip()

    if not output_filename:
        raise SystemExit("Не указано имя выходного файла")

    if Path(args.filename).resolve() == Path(output_filename).resolve():
        raise SystemExit(
            "Ошибка: исходный и выходной файлы должны различаться"
        )

    try:
        with open_file(args.filename) as file:
            surnames = extract_surnames(file)

    except UnicodeError as e:
        print(f"Ошибка кодировки файла: {e}")
        raise SystemExit(1)

    surnames.sort()

    save_surnames_in_file(output_filename, surnames)


if __name__ == '__main__':
    main()
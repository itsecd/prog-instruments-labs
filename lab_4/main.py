from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

from iterator import FilePathIterator
from models import ScraperConfig
from scraper import MixkitAudioScraper
from storage import save_annotation


def positive_int(value: str) -> int:
    """Валидатор аргумента argparse: принимает только целые числа > 0."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Ожидалось целое число, получено: '{value}'."
        ) from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Значение должно быть больше нуля.")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    """Создает и настраивает парсер аргументов командной строки."""
    default_config = ScraperConfig()
    parser = argparse.ArgumentParser(
        description="Программа для скачивания аудиофайлов с Mixkit и создания CSV-аннотации."
    )
    parser.add_argument(
        "-l", "--limit",
        type=positive_int,
        default=5,
        help="Количество скачиваемых файлов (целое число > 0, по умолчанию: 5).",
    )
    parser.add_argument(
        "-d", "--dataset-dir", "--dataset_dir",
        dest="dataset_dir",
        type=Path,
        default=Path("dataset"),
        help="Папка для сохранения аудиофайлов (по умолчанию: dataset).",
    )
    parser.add_argument(
        "-a", "--annotation-file", "--annotation_file",
        dest="annotation_file",
        type=Path,
        default=Path("annotation.csv"),
        help="Путь к файлу CSV-аннотации (по умолчанию: annotation.csv).",
    )
    parser.add_argument(
        "-u", "--url",
        type=str,
        default=default_config.base_url,
        help=f"URL категории Mixkit (по умолчанию: {default_config.base_url}).",
    )
    parser.add_argument(
        "--preview",
        type=positive_int,
        default=3,
        help="Сколько путей вывести при проверке итератора (по умолчанию: 3).",
    )
    return parser


def preview_annotation(annotation_file: Path, preview_count: int) -> None:
    """Выводит первые `preview_count` путей из файла аннотации."""
    file_iter = FilePathIterator(annotation_file)
    print(f"Проверка итератора для файла: {annotation_file}")

    for index, path in enumerate(itertools.islice(file_iter, preview_count), start=1):
        print(f"Файл {index}: {path}")


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI-приложения."""
    args = build_parser().parse_args(argv)

    config = ScraperConfig(base_url=args.url)
    with MixkitAudioScraper(config=config) as scraper:
        records = scraper.scrape(limit=args.limit, save_dir=args.dataset_dir)

    if not records:
        print("Файлы не были скачаны. Завершение работы.", file=sys.stderr)
        return 1

    try:
        save_annotation(records, args.annotation_file)
        print(f"Аннотация успешно сохранена в: {args.annotation_file}")
        preview_annotation(args.annotation_file, args.preview)
    except (OSError, ValueError) as exc:
        print(f"Ошибка при работе с аннотацией: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
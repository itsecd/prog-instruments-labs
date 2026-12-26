"""Запуск анализа аудиозаписей из командной строки."""

import argparse
import sys
from pathlib import Path

from analysis import build_dataframe, prepare_tables
from reports import plot_histogram, save_tables


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Разбирает параметры и вычисляет пути с учётом общей папки вывода."""
    parser = argparse.ArgumentParser(description="Анализ амплитуд аудиозаписей")
    parser.add_argument(
        "-a",
        "--annotation_csv",
        type=Path,
        default=Path("downloads/annotation.csv"),
        help="CSV с путями к аудиофайлам",
    )
    parser.add_argument(
        "-o",
        "--output_dir",
        type=Path,
        default=Path("analysis"),
        help="Общая папка результатов (по умолчанию analysis)",
    )
    parser.add_argument(
        "-d",
        "--dataframe_dir",
        type=Path,
        help="Отдельная папка для таблиц",
    )
    parser.add_argument(
        "-g",
        "--graphics_dir",
        type=Path,
        help="Отдельная папка для графика",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Сохранить график без открытия окна",
    )
    args = parser.parse_args(argv)
    args.dataframe_dir = args.dataframe_dir or args.output_dir / "dataframe"
    args.graphics_dir = args.graphics_dir or args.output_dir / "graphics"
    return args


def main(
    annotation_csv: str | Path,
    dataframe_dir: str | Path,
    graphics_dir: str | Path,
    *,
    show: bool = True,
) -> None:
    """Выполняет анализ и сохраняет три таблицы и гистограмму."""
    data = build_dataframe(annotation_csv)
    ordered, selected = prepare_tables(data)
    save_tables(Path(dataframe_dir), data, ordered, selected)
    plot_histogram(ordered, Path(graphics_dir) / "amplitude_histogram.png", show=show)


def cli(argv: list[str] | None = None) -> int:
    """Сообщает об ошибках ввода и вывода и возвращает код завершения."""
    args = get_args(argv)
    try:
        main(
            args.annotation_csv,
            args.dataframe_dir,
            args.graphics_dir,
            show=not args.no_show,
        )
    except (OSError, ValueError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(cli())

"""Command-line interface for catalog processing."""

import argparse
import logging
from pathlib import Path

from .export import write_csv
from .log_config import LEVELS, configure_logging
from .parser import parse_catalog


logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Извлечение товаров из HTML в CSV")
    parser.add_argument("input", nargs="?", type=Path, default=Path("data/catalog.html"))
    parser.add_argument("output", nargs="?", type=Path, default=Path("data/products.csv"))
    parser.add_argument("--log-level", choices=LEVELS, default="INFO", help="Уровень логирования")
    parser.add_argument(
        "--log-file", type=Path, default=Path("logs/catalog.log"), help="Путь к журналу"
    )
    args = parser.parse_args()

    # Do not let the logging handler append records to a data file.
    if args.log_file.resolve() in (args.input.resolve(), args.output.resolve()):
        parser.error("Файл журнала должен отличаться от входного и выходного файлов")
    try:
        configure_logging(args.log_level, args.log_file)
    except OSError as error:
        parser.error(f"Не удалось открыть журнал: {error}")

    logger.info("app.started input=%r output=%r", str(args.input), str(args.output))
    try:
        source = args.input.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        logger.exception("input.failed path=%r", str(args.input))
        raise SystemExit(1) from None
    logger.info("input.loaded path=%r characters=%d", str(args.input), len(source))

    rows, errors = parse_catalog(source)
    try:
        write_csv(args.output, rows)
    except (OSError, UnicodeError):
        logger.exception("csv.failed path=%r", str(args.output))
        raise SystemExit(1) from None

    print(f"Сохранено товаров: {len(rows)}")
    print(f"Ошибок: {len(errors)}")
    for error in errors:
        print(error)
    print(f"CSV: {args.output}")
    logger.info("app.finished accepted=%d diagnostics=%d", len(rows), len(errors))

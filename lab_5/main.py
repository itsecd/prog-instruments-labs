"""Main module for Lab 2 Variant 21."""

import argparse
import logging

from downloader import create_csv, download_files
from parser_module import collect_audio_links

logger = logging.getLogger(__name__)


def configure_logging(verbose: bool) -> None:
    """Configure logging for the application and its HTTP dependency."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def main() -> None:
    """Program entry point."""
    parser = argparse.ArgumentParser(description="Lab 2 Variant 21")
    parser.add_argument("--save_path", required=True)
    parser.add_argument("--csv_path", required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--min_duration", type=int, default=10)

    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    configure_logging(args.verbose)
    logger.info(
        "Начало сбора: нужно %d файлов, длительность свыше %d с",
        args.count,
        args.min_duration,
    )

    if args.count < 50 or args.count > 1000:
        logger.error("Количество должно быть от 50 до 1000")
        return

    links = collect_audio_links(args.min_duration, args.count)

    if not links:
        logger.warning("Подходящих файлов не найдено.")
        return

    if len(links) < args.count:
        logger.warning("Найдено %d из %d файлов", len(links), args.count)

    downloaded = download_files(links, args.save_path)
    if create_csv(downloaded, args.csv_path):
        logger.info("Готово. Сохранено %d из %d файлов", len(downloaded), len(links))


if __name__ == "__main__":
    main()

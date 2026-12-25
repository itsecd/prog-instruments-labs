import os
import csv
import random
import argparse
import time
import logging
from logging.config import dictConfig

from icrawler.builtin import BingImageCrawler


ALLOWED_COLORS = ["red", "green", "blue", "yellow", "black", "white", "orange", "purple", "brown", "gray"]


logger = logging.getLogger(__name__)


def configure_logging() -> None:
    """Настройка логирования в консоль и файл."""
    dictConfig({
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "standard": {
                "format": (
                    "%(asctime)s | %(levelname)s | %(name)s | "
                    "%(funcName)s:%(lineno)d | %(message)s"
                )
            }
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "level": "INFO",
                "formatter": "standard",
                "stream": "ext://sys.stdout",
            },
            "file": {
                "class": "logging.handlers.RotatingFileHandler",
                "level": "DEBUG",
                "formatter": "standard",
                "filename": "app.log",
                "maxBytes": 1024 * 1024,
                "backupCount": 3,
                "encoding": "utf-8",
            },
        },
        "loggers": {
            __name__: {
                "level": "DEBUG",
                "handlers": ["console", "file"],
                "propagate": False,
            }
        },
        "root": {
            "level": "WARNING",
            "handlers": ["console", "file"],
        },
    })


def parse_arguments() -> argparse.Namespace:
    """
    Парсинг аргументов командной строки
    """

    parser = argparse.ArgumentParser(description='Скачивание изображений змей по цветам')
    parser.add_argument('-c', '--colors', nargs='+', required=True,
                       help='Список цветов для поиска. Допустимые цвета: {", ".join(ALLOWED_COLORS)}')
    parser.add_argument('-t', '--total_count', type=int, required=True,
                       help='Общее количество изображений (50-1000)')
    parser.add_argument('-o', '--output_dir', type=str, default='snake_images',
                       help='Папка для сохранения изображений')
    parser.add_argument('-a', '--annotation', type=str, default='annotation.csv',
                       help='Файл для аннотации (CSV)')
    return parser.parse_args()


def validate_colors(colors: list[str]) -> list[str]:
    """
    Проверка корректности введенных цветов
    """

    logger.debug("Validating colors: %s", colors)
    validated_colors = []
    invalid_colors = []

    for color in colors:
        cleaned_color = color.strip().lower()
        if cleaned_color in ALLOWED_COLORS:
            validated_colors.append(cleaned_color)
        else:
            invalid_colors.append(color)

    if invalid_colors:
        raise ValueError(f"Invalid colors: {invalid_colors}. Allowed colors: {', '.join(ALLOWED_COLORS)}")

    logger.debug("Validated colors: %s", validated_colors)
    return validated_colors


def download_colored_snakes(colors: list[str], total_count: int, output_dir: str) -> None:
    """
    Скачивание изображений змей разных цветов в одну папку
    """

    logger.debug("Requested image count: %d", total_count)
    if not 50 <= total_count <= 1000:
        raise ValueError("Total image count must be between 50 and 1000")

    colors = validate_colors(colors)

    os.makedirs(output_dir, exist_ok=True)
    logger.info("Output directory is ready: %s", output_dir)

    counts = [1] * len(colors)
    for _ in range(total_count - len(colors)):
        counts[random.randint(0, len(colors) - 1)] += 1

    logger.info("Requested total image count: %d", total_count)
    for color, count in zip(colors, counts):
        logger.debug("Image allocation: color=%s, count=%d", color, count)

    time.sleep(5)


    for color, count in zip(colors, counts):

        color_dir = os.path.join(output_dir, color)
        os.makedirs(color_dir, exist_ok=True)

        logger.info(
            "Starting image download: color=%s, requested=%d, directory=%s",
            color, count, color_dir
        )

        crawler = BingImageCrawler(storage={'root_dir': color_dir})
        crawler.crawl(keyword=f"snake {color}", max_num=count)
        logger.info("Crawler finished: color=%s", color)


def create_annotation(output_dir: str, annotation_file: str) -> None:
    """
    Создание CSV файла с аннотацией путей к изображениям
    """

    logger.info("Creating CSV annotation from directory: %s", output_dir)
    image_paths = []
    for root, dirs, files in os.walk(output_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                abs_path = os.path.abspath(os.path.join(root, file))
                rel_path = os.path.relpath(os.path.join(root, file))
                image_paths.append([abs_path, rel_path])

    data = [["Абсолютный путь", "Относительный путь"]] + image_paths

    with open(annotation_file, "w", newline="", encoding="utf-8-sig") as file:
        csv.writer(file).writerows(data)

    logger.info("CSV annotation created: %s, records=%d", annotation_file, len(image_paths))
    if not image_paths:
        logger.warning("No images found in directory: %s", output_dir)


class ImageIterator:
    """
    Итератор по путям к файлам из CSV аннотации
    """

    def __init__(self, annotation_file: str):
        self.annotation_file = annotation_file
        self.data = []
        self.index = 0

    def __iter__(self):
        if os.path.exists(self.annotation_file):
            with open(self.annotation_file, 'r', encoding='utf-8-sig') as file:
                reader = csv.reader(file)
                next(reader)
                self.data = [row for row in reader]
            logger.debug(
                "Iterator loaded annotation: %s, records=%d",
                self.annotation_file, len(self.data)
            )
        else:
            self.data = []
            logger.warning("Annotation file not found: %s", self.annotation_file)
        self.index = 0
        return self

    def __next__(self):
        if self.index < len(self.data):
            result = self.data[self.index]
            self.index += 1
            return result
        else:
            logger.debug("Iterator exhausted: records=%d", self.index)
            raise StopIteration


def main() -> None:
    configure_logging()
    logger.info("Application started")
    try:
        try:
            args = parse_arguments()
        except SystemExit as exc:
            if exc.code != 0:
                logger.error("Command-line argument parsing failed: exit code=%s", exc.code)
            raise
        logger.debug("Command-line arguments parsed: %s", args)

        download_colored_snakes(args.colors, args.total_count, args.output_dir)
        create_annotation(args.output_dir, args.annotation)

        logger.info("Starting iterator demonstration: %s", args.annotation)
        iterator = ImageIterator(args.annotation)

        for i, (abs_path, rel_path) in enumerate(iterator):
            print(f"  {i+1}. {os.path.basename(rel_path)}")

        logger.info("Application finished successfully")
    except Exception:
        logger.exception("Application failed")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()

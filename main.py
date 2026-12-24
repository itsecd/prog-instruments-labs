import argparse
import csv
import logging
import logging.config
from dataclasses import dataclass
from pathlib import Path

from icrawler.builtin import BingImageCrawler


COLORS = ("white", "black", "red", "blue", "yellow", "green",
          "orange", "pink", "purple", "gray", "brown")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
logger = logging.getLogger("football_dataset")


def configure_logging() -> None:
    Path("logs").mkdir(exist_ok=True)
    logging.config.dictConfig({
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "standard": {
                "format": "%(asctime)s | %(levelname)-8s | "
                          "%(name)s | %(funcName)s:%(lineno)d | %(message)s"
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
                "class": "logging.FileHandler",
                "level": "DEBUG",
                "formatter": "standard",
                "filename": "logs/application.log",
                "encoding": "utf-8",
            },
        },
        "loggers": {
            "football_dataset": {
                "handlers": ["console", "file"],
                "level": "DEBUG",
                "propagate": False,
            }
        },
    })


@dataclass(frozen=True)
class SearchTask:
    color: str
    limit: int

    @property
    def query(self) -> str:
        return f"{self.color} soccer ball football isolated photo"


def read_options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a football image dataset by color."
    )
    parser.add_argument("-c", "--colors", nargs="+", required=True)
    parser.add_argument("-t", "--total-count", "--total_count",
                        type=int, required=True)
    parser.add_argument("-o", "--output-dir", "--output_dir",
                        type=Path, default=Path("football_images"))
    parser.add_argument("-a", "--annotation", type=Path,
                        default=Path("annotation.csv"))
    return parser.parse_args()


def build_plan(colors: list[str], total: int) -> list[SearchTask]:
    selected = list(dict.fromkeys(color.strip().lower() for color in colors))
    if not selected or any(color not in COLORS for color in selected):
        raise ValueError(f"Choose colors from: {', '.join(COLORS)}")
    if not 50 <= total <= 1000:
        raise ValueError("Total image count must be between 50 and 1000.")
    base, remainder = divmod(total, len(selected))
    return [
        SearchTask(color, base + int(index < remainder))
        for index, color in enumerate(selected)
    ]


def image_files(folder: Path) -> list[Path]:
    return sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def prepare_directory(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError("Output directory must be empty. Choose a new one.")


def collect_images(root: Path, tasks: list[SearchTask]) -> int:
    downloaded = 0
    for task in tasks:
        folder = root / task.color
        folder.mkdir(parents=True, exist_ok=True)
        print(f"Searching for {task.color} footballs: {task.limit}")
        crawler = BingImageCrawler(storage={"root_dir": str(folder)})
        crawler.crawl(keyword=task.query, max_num=task.limit)
        actual = len(image_files(folder))
        downloaded += actual
        if actual < task.limit:
            print(f"Only {actual} of {task.limit} images found.")
    return downloaded


def write_annotation(root: Path, destination: Path) -> int:
    images = image_files(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["color", "absolute_path", "relative_path"])
        for path in images:
            relative = path.relative_to(root)
            writer.writerow([relative.parts[0], path.resolve(), relative])
    return len(images)


class DatasetIndex:
    def __init__(self, filename: Path):
        self.filename = filename

    def __iter__(self):
        with self.filename.open("r", encoding="utf-8-sig", newline="") as file:
            yield from csv.DictReader(file)


def show_preview(filename: Path, limit: int = 5) -> None:
    index = DatasetIndex(filename)
    print("Dataset preview:")
    for number, row in enumerate(index, start=1):
        print(f"{number}. {row['relative_path']} ({row['color']})")
        if number >= limit:
            break


def main() -> int:
    options = read_options()
    try:
        configure_logging()
    except (OSError, ValueError):
        print("Error: failed to initialize logging.")
        return 1

    logger.info("Dataset collection started")
    try:
        tasks = build_plan(options.colors, options.total_count)
        prepare_directory(options.output_dir)
        downloaded = collect_images(options.output_dir, tasks)
        records = write_annotation(options.output_dir, options.annotation)
        show_preview(options.annotation)
        logger.info("Collection completed: downloaded=%d; records=%d",
                    downloaded, records)
        logger.info("Requested image count: %d", options.total_count)
        return 0
    except (ValueError, OSError) as exc:
        logger.error("Dataset collection failed: %s", exc)
        return 1
    except Exception as exc:
        logger.exception("Unexpected dataset collection failure")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

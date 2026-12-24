import argparse
import csv
from dataclasses import dataclass
from pathlib import Path


COLORS = ("white", "black", "red", "blue", "yellow", "green",
          "orange", "pink", "purple", "gray", "brown")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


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
    # Import only for network collection, so local profiling needs no crawler.
    from icrawler.builtin import BingImageCrawler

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
    # Cache path calculations for each shared parent directory.
    parent_paths: dict[Path, tuple[Path, Path]] = {}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["color", "absolute_path", "relative_path"])
        for path in images:
            parent = path.parent
            if parent not in parent_paths:
                parent_paths[parent] = (parent.relative_to(root), parent.resolve())
            relative_parent, absolute_parent = parent_paths[parent]
            relative = relative_parent / path.name
            # A symbolic link can refer outside its parent: preserve resolve().
            absolute = path.resolve() if path.is_symlink() else absolute_parent / path.name
            writer.writerow([relative.parts[0], absolute, relative])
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
        tasks = build_plan(options.colors, options.total_count)
        prepare_directory(options.output_dir)
        downloaded = collect_images(options.output_dir, tasks)
        records = write_annotation(options.output_dir, options.annotation)
        show_preview(options.annotation)
        print(f"Downloaded {downloaded} images; CSV contains {records} rows.")
        print(f"Requested images: {options.total_count}.")
        return 0
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}")
        return 1
    except Exception as exc:
        print(f"Unexpected error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

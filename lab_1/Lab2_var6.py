import argparse
import csv
import os
import sys
from pathlib import Path

from icrawler.builtin import BingImageCrawler

FILE = "annotation.csv"
COLORS = ["red", "green", "blue", "yellow", "black", "white"]
IMAGE_EXT = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    """Принимает цвет и кол-во PNG в виде аргумента."""
    parser = argparse.ArgumentParser(
        description=(
            "Скачивание изображений черепах заданных цветов с использованием "
            "icrawler. Пример: python Lab2_var6.py --colors red --num_images 50"
        )
    )
    parser.add_argument(
        "--colors",
        nargs="+",
        required=True,
        help=(
            f"Цвета для поиска: {', '.join(COLORS)}. "
            "Выберите один или несколько (например: red blue)"
        ),
    )
    parser.add_argument(
        "--num_images",
        type=int,
        required=True,
        help="Общее количество изображений для скачивания (от 50 до 1000).",
    )
    return parser.parse_args()


def get_valid_colors(colors: list[str]) -> list[str]:
    """Приведение текста в нижний регистр и валидация цветов."""
    valid_list: list[str] = []
    invalid_list: list[str] = []
    for color in colors:
        cleaned_color = color.strip().lower()
        if cleaned_color in COLORS:
            valid_list.append(cleaned_color)
        else:
            invalid_list.append(color)

    if invalid_list:
        raise ValueError(f"Недопустимые цвета: {invalid_list}. Допустимые: {COLORS}")

    return valid_list


def validate_total_images(total_images: int) -> None:
    """Проверка количества фотографий."""
    if not (10 <= total_images <= 1000):
        raise ValueError("Количество изображений должно быть от 50 до 1000.")


def distribute_num_images(
    selected_colors: list[str], total_images: int
) -> tuple[int, int]:
    """Распределяет общее кол-во изображений на каждый цвет."""
    num_colors = len(selected_colors)
    images_per_color = total_images // num_colors
    remainder = total_images % num_colors
    return images_per_color, remainder


def create_dir() -> str:
    """Создание папки turtle_images."""
    base_dir = "turtle_images"
    os.makedirs(base_dir, exist_ok=True)
    return base_dir


def search_download(
    selected_colors: list[str],
    images_per_color: int,
    remainder: int,
    base_dir: str,
) -> None:
    """Скачивание изображений под каждый цвет."""
    for i, color in enumerate(selected_colors):
        count = images_per_color + (1 if i < remainder else 0)
        search_keyword = f"turtle {color}"
        print(f"Скачивание {count} изображений по запросу: '{search_keyword}'")

        crawler = BingImageCrawler(storage={"root_dir": os.path.join(base_dir, color)})
        crawler.crawl(keyword=search_keyword, max_num=count)

    print(f"Загрузка завершена. Изображения сохранены в папку '{base_dir}'.")


def collect_image_paths(base_dir: str) -> list[tuple[str, str]]:
    """Собирает все .jpg/.jpeg/.png файлы в base_dir рекурсивно."""
    paths: list[tuple[str, str]] = []
    base_path = Path(base_dir).resolve()
    for file_path in base_path.rglob("*"):
        if file_path.suffix.lower() in IMAGE_EXT:
            relative = str(file_path.relative_to(Path.cwd()))
            absolute = str(file_path.resolve())
            paths.append((absolute, relative))
    return paths


def write_annotation_csv(paths: list[tuple[str, str]], csv_file: str = FILE) -> None:
    """Записывает абсолютные и относительные пути turtle_images в CSV."""
    with open(csv_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["absolute_path", "relative_path"])
        writer.writerows(paths)
    print(f"Аннотация сохранена в '{csv_file}'")


class ImageIterator:
    """Итератор по путям к изображениям."""

    def __init__(self, source: str) -> None:
        self.paths: list[str] = []
        source_path = Path(source)

        if source_path.is_file() and source_path.suffix.lower() == ".csv":
            with open(source_path, encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if not {"absolute_path", "relative_path"}.issubset(
                    set(reader.fieldnames or [])
                ):
                    raise ValueError(
                        "CSV должен содержать колонки 'absolute_path' и 'relative_path'"
                    )
                self.paths = [row["absolute_path"] for row in reader]

        elif source_path.is_dir():
            for file in source_path.rglob("*"):
                if file.suffix.lower() in IMAGE_EXT:
                    self.paths.append(str(file.resolve()))
        else:
            raise ValueError(
                f"Источник '{source}' не является ни существующей папкой, "
                f"ни CSV-файлом."
            )

        self._index = 0

    def __iter__(self) -> "ImageIterator":
        return self

    def __next__(self) -> str:
        if self._index < len(self.paths):
            path = self.paths[self._index]
            self._index += 1
            return path
        raise StopIteration


def main() -> None:
    args = parse_args()
    try:
        colors = args.colors
        total_images = args.num_images

        validate_total_images(total_images)
        selected_colors = get_valid_colors(colors)
        images_per_color, remainder = distribute_num_images(
            selected_colors, total_images
        )

        base_dir = create_dir()
        search_download(selected_colors, images_per_color, remainder, base_dir)
        write_annotation_csv(collect_image_paths(base_dir))

        print("\nПример: первые 3 пути через ImageIterator:")
        image_iter = ImageIterator(FILE)
        for i, path in enumerate(image_iter):
            if i >= 3:
                break
            print(f"  {i + 1}. {path}")

    except Exception as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

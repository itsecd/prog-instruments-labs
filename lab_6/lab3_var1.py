import argparse
import logging
import os
from pathlib import Path
from typing import Optional

import cv2

from image_processing import (
    get_image_info,
    crop_image_from_top_left,
    get_all_images_in_dir,
)
from image_visualization import show_comparison

logger = logging.getLogger("image_cropper.app")
CROPPED_SUFFIX = "_cropped"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Обрезка всех изображений в папке до заданных размеров"
    )
    parser.add_argument("-i", "--input_dir", type=str, required=True, help="Путь к папке с изображениями")
    parser.add_argument("-o", "--output_dir", type=str, required=True, help="Папка для сохранения результатов")
    parser.add_argument("-w", "--width", type=int, required=True, help="Ширина обрезки в пикселях")
    parser.add_argument("-H", "--height", type=int, required=True, help="Высота обрезки в пикселях")
    parser.add_argument("--show", action="store_true", help="Показывать сравнение изображений")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.width <= 0 or args.height <= 0:
        raise ValueError("Ширина и высота должны быть положительными числами.")


def process_image(
    img_path: str,
    output_dir: str,
    width: int,
    height: int,
    show: bool = False,
) -> Optional[str]:
    filename = os.path.basename(img_path)
    img = cv2.imread(img_path)
    if img is None:
        logger.error("Не удалось загрузить: %s", filename)
        return None

    img_w, img_h = get_image_info(img)
    cropped = crop_image_from_top_left(img, width, height)

    name, ext = os.path.splitext(filename)
    output_path = os.path.join(output_dir, f"{name}{CROPPED_SUFFIX}{ext}")

    if not cv2.imwrite(output_path, cropped):
        logger.error("Не удалось сохранить: %s", output_path)
        return None

    if show:
        show_comparison(
            img,
            cropped,
            f"Исходное: {filename} ({img_w}x{img_h})",
            f"Обрезанное: {filename} ({width}x{height})",
        )

    return output_path


def main() -> None:
    args = parse_args()
    try:
        validate_args(args)
    except ValueError as e:
        logger.error("Ошибка аргументов: %s", e)
        return

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    files = get_all_images_in_dir(args.input_dir)
    if not files:
        return

    for i, path in enumerate(files, 1):
        process_image(path, args.output_dir, args.width, args.height, show=args.show)


if __name__ == "__main__":
    main()
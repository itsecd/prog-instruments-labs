import argparse
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from image_processing import (
    get_image_info,
    crop_image_from_top_left,
    get_all_images_in_dir,
)
from image_visualization import show_comparison

CROPPED_SUFFIX = "_cropped"


def parse_args() -> argparse.Namespace:
    """
    Парсит аргументы командной строки.

    :return: Объект с аргументами.
    """
    parser = argparse.ArgumentParser(
        description="Обрезка всех изображений в папке до заданных размеров"
    )

    parser.add_argument(
        "-i", "--input_dir",
        type=str,
        required=True,
        help="Путь к папке с изображениями",
    )

    parser.add_argument(
        "-o", "--output_dir",
        type=str,
        required=True,
        help="Папка для сохранения результатов",
    )

    parser.add_argument(
        "-w", "--width",
        type=int,
        required=True,
        help="Ширина обрезки в пикселях (должна быть > 0)",
    )

    parser.add_argument(
        "-H", "--height",
        type=int,
        required=True,
        help="Высота обрезки в пикселях (должна быть > 0)",
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Показывать сравнение изображений (по умолчанию выключено)",
    )

    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    """
    Проверяет корректность аргументов.

    :raises ValueError: Если аргументы некорректны.
    """
    if args.width <= 0 or args.height <= 0:
        raise ValueError("Ширина и высота должны быть положительными числами.")


def process_image(
    img_path: str,
    output_dir: str,
    width: int,
    height: int,
    show: bool = False,
) -> Optional[str]:
    """
    Обрабатывает одно изображение: читает, обрезает и сохраняет.

    :param img_path: Путь к исходному изображению.
    :param output_dir: Папка для сохранения результата.
    :param width: Ширина обрезки.
    :param height: Высота обрезки.
    :param show: Флаг визуализации результата.
    :return: Путь к сохранённому файлу или None, если обработка не удалась.
    """
    filename = os.path.basename(img_path)
    img = cv2.imread(img_path)

    if img is None:
        print(f"  Ошибка загрузки: {filename}")
        return None

    img_w, img_h = get_image_info(img)
    cropped = crop_image_from_top_left(img, width, height)

    name, ext = os.path.splitext(filename)
    output_filename = f"{name}{CROPPED_SUFFIX}{ext}"
    output_path = os.path.join(output_dir, output_filename)

    cv2.imwrite(output_path, cropped)
    print(f"  Сохранено: {output_filename}")

    if show:
        show_comparison(
            img,
            cropped,
            f"Исходное: {filename} ({img_w}x{img_h})",
            f"Обрезанное: {filename} ({width}x{height})",
        )

    return output_path


def main() -> None:
    """Точка входа: парсит аргументы и обрабатывает все изображения."""
    args = parse_args()

    try:
        validate_args(args)
    except ValueError as e:
        print(f"Ошибка аргументов: {e}")
        return

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    image_files = get_all_images_in_dir(args.input_dir)
    if not image_files:
        print(f"В папке {args.input_dir} не найдено изображений")
        return

    print(f"Найдено {len(image_files)} изображений")

    for i, img_path in enumerate(image_files, 1):
        print(f"[{i}/{len(image_files)}] Обработка: {os.path.basename(img_path)}")
        process_image(
            img_path,
            args.output_dir,
            args.width,
            args.height,
            show=args.show,
        )
        print()

    print(f"Готово! Все изображения сохранены в: {args.output_dir}")


if __name__ == "__main__":
    main()
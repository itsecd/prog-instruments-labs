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
from logger_config import setup_logging

CROPPED_SUFFIX = "_cropped"
logger = logging.getLogger("image_cropper.app")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Обрезка всех изображений в папке до заданных размеров"
    )
    parser.add_argument("-i", "--input_dir", type=str, required=True, help="Путь к папке с изображениями")
    parser.add_argument("-o", "--output_dir", type=str, required=True, help="Папка для сохранения результатов")
    parser.add_argument("-w", "--width", type=int, required=True, help="Ширина обрезки в пикселях (должна быть > 0)")
    parser.add_argument("-H", "--height", type=int, required=True, help="Высота обрезки в пикселях (должна быть > 0)")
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
    logger.info("Обработка файла: %s", filename)

    img = cv2.imread(img_path)
    if img is None:
        logger.error("Не удалось загрузить изображение: %s", img_path)
        return None

    img_w, img_h = get_image_info(img)
    cropped = crop_image_from_top_left(img, width, height)

    name, ext = os.path.splitext(filename)
    output_filename = f"{name}{CROPPED_SUFFIX}{ext}"
    output_path = os.path.join(output_dir, output_filename)

    if not cv2.imwrite(output_path, cropped):
        logger.error("Не удалось сохранить файл: %s", output_path)
        return None

    logger.debug("Файл сохранён: %s", output_path)

    if show:
        logger.debug("Отображение сравнения для %s", filename)
        show_comparison(
            img,
            cropped,
            f"Исходное: {filename} ({img_w}x{img_h})",
            f"Обрезанное: {filename} ({width}x{height})",
        )

    return output_path


def main() -> None:
    setup_logging()
    logger.info("Запуск приложения")

    args = parse_args()
    logger.debug("Аргументы командной строки: %s", vars(args))

    try:
        validate_args(args)
    except ValueError as e:
        logger.error("Ошибка валидации аргументов: %s", e)
        return

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    image_files = get_all_images_in_dir(args.input_dir)
    if not image_files:
        logger.warning("Работа завершена: нет файлов для обработки")
        return

    processed = 0
    failed = 0

    for i, img_path in enumerate(image_files, 1):
        logger.info("[%d/%d] Файл: %s", i, len(image_files), os.path.basename(img_path))
        result = process_image(img_path, args.output_dir, args.width, args.height, show=args.show)
        if result:
            processed += 1
        else:
            failed += 1

    if failed:
        logger.warning("Обработка завершена с ошибками: успешно %d, с ошибками %d", processed, failed)
    else:
        logger.info("Обработка успешно завершена: обработано %d файлов", processed)


if __name__ == "__main__":
    main()
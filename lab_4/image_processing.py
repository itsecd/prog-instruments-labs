import os
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}


def get_image_info(img: np.ndarray) -> Tuple[int, int]:
    """
    Возвращает ширину и высоту изображения.

    :param img: Изображение в виде numpy-массива.
    :return: Кортеж (ширина, высота).
    """
    height, width = img.shape[:2]
    return width, height


def crop_image_from_top_left(
    img: np.ndarray, crop_width: int, crop_height: int
) -> np.ndarray:
    """
    Обрезает изображение, начиная с левого верхнего угла.

    Если запрошенные размеры превышают размеры изображения,
    обрезка выполняется по фактическим размерам.

    :param img: Исходное изображение.
    :param crop_width: Желаемая ширина обрезки.
    :param crop_height: Желаемая высота обрезки.
    :return: Обрезанное изображение.
    """
    height, width = img.shape[:2]
    actual_width = min(crop_width, width)
    actual_height = min(crop_height, height)

    return img[0:actual_height, 0:actual_width]


def get_all_images_in_dir(input_dir: str) -> List[str]:
    """
    Рекурсивно находит все изображения в указанной директории.

    :param input_dir: Путь к папке для поиска.
    :return: Список путей к найденным изображениям.
    """
    image_files: List[str] = []

    for root, _, files in os.walk(input_dir):
        for file in files:
            if Path(file).suffix.lower() in IMAGE_EXTENSIONS:
                image_files.append(os.path.join(root, file))

    return image_files
import logging
import os
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

logger = logging.getLogger("image_cropper.image_processing")

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}


def get_image_info(img: np.ndarray) -> Tuple[int, int]:
    """Возвращает ширину и высоту изображения."""
    height, width = img.shape[:2]
    logger.debug("Определён размер изображения: %dx%d", width, height)
    return width, height


def crop_image_from_top_left(
    img: np.ndarray, crop_width: int, crop_height: int
) -> np.ndarray:
    """Обрезает изображение, начиная с левого верхнего угла."""
    height, width = img.shape[:2]
    actual_width = min(crop_width, width)
    actual_height = min(crop_height, height)

    if actual_width < crop_width or actual_height < crop_height:
        logger.warning(
            "Запрошенный размер обрезки (%dx%d) превышает размер изображения (%dx%d); "
            "используется фактический размер %dx%d",
            crop_width, crop_height, width, height, actual_width, actual_height,
        )

    return img[0:actual_height, 0:actual_width]


def get_all_images_in_dir(input_dir: str) -> List[str]:
    """Рекурсивно находит все изображения в указанной директории."""
    image_files: List[str] = []
    logger.info("Поиск изображений в директории: %s", input_dir)

    for root, _, files in os.walk(input_dir):
        for file in files:
            if Path(file).suffix.lower() in IMAGE_EXTENSIONS:
                image_files.append(os.path.join(root, file))

    logger.info("Найдено изображений: %d", len(image_files))
    if not image_files:
        logger.warning("В директории %s не найдено ни одного изображения", input_dir)

    return image_files
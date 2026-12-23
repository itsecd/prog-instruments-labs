from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np


def _to_rgb(img: np.ndarray) -> np.ndarray:
    """
    Конвертирует изображение из BGR в RGB, если оно цветное.
    Если изображение одноканальное, возвращает его без изменений.

    :param img: Исходное изображение.
    :return: Изображение в формате RGB (или без изменений для grayscale).
    """
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def show_comparison(
    original: np.ndarray,
    processed: np.ndarray,
    title_original: str,
    title_processed: str,
) -> None:
    """
    Отображает сравнение двух изображений рядом.

    :param original: Исходное изображение.
    :param processed: Обработанное изображение.
    :param title_original: Заголовок для исходного изображения.
    :param title_processed: Заголовок для обработанного изображения.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    images_and_titles = (
        (_to_rgb(original), title_original),
        (_to_rgb(processed), title_processed),
    )

    for ax, (img, title) in zip(axes, images_and_titles):
        ax.imshow(img)
        ax.set_title(title)
        ax.axis('off')

    plt.tight_layout()
    plt.show()
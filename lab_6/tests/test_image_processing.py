import os

import numpy as np
import pytest

from image_processing import (
    get_image_info,
    crop_image_from_top_left,
    get_all_images_in_dir,
)


def test_get_image_info_color(color_image):
    width, height = get_image_info(color_image)
    assert (width, height) == (200, 100)


def test_get_image_info_grayscale(grayscale_image):
    width, height = get_image_info(grayscale_image)
    assert (width, height) == (80, 50)


@pytest.mark.parametrize(
    "crop_w, crop_h, expected_shape",
    [
        (50, 30, (30, 50, 3)),
        (200, 100, (100, 200, 3)),
        (500, 500, (100, 200, 3)),   # больше исходного -> берём исходный
        (1, 1, (1, 1, 3)),
    ],
)
def test_crop_image_from_top_left_parametrized(color_image, crop_w, crop_h, expected_shape):
    cropped = crop_image_from_top_left(color_image, crop_w, crop_h)
    assert cropped.shape == expected_shape


def test_crop_image_from_top_left_content(color_image):
    # Заполним уникальными значениями, чтобы проверить, что берётся именно верхний левый угол
    color_image[:10, :10] = 255
    cropped = crop_image_from_top_left(color_image, 10, 10)
    assert np.all(cropped == 255)


def test_get_all_images_in_dir(image_dir):
    found = get_all_images_in_dir(str(image_dir))
    names = sorted(os.path.basename(p) for p in found)
    assert names == ["a.jpg", "b.png", "c.jpeg"]


def test_get_all_images_in_dir_empty(tmp_path):
    assert get_all_images_in_dir(str(tmp_path)) == []
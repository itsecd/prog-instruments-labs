import sys
import cv2
import numpy as np
import pytest
import image_processor as ip


@pytest.mark.parametrize("threshold", [0, 127, 255])
def test_valid_threshold(tmp_path, threshold):
    path = tmp_path / "input.png"
    path.touch()
    ip.validate_arguments(str(path), threshold)


@pytest.mark.parametrize("threshold", [-1, 256])
def test_invalid_threshold(tmp_path, threshold):
    path = tmp_path / "input.png"
    path.touch()
    with pytest.raises(ValueError):
        ip.validate_arguments(str(path), threshold)


def test_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        ip.validate_arguments(str(tmp_path / "missing.png"), 127)


@pytest.mark.parametrize("threshold, expected", [
    (0, [0, 255, 255, 255]),
    (127, [0, 0, 255, 255]),
    (255, [0, 0, 0, 0]),
])
def test_binarization(threshold, expected):
    image = np.array([[[v, v, v] for v in [0, 127, 128, 255]]], dtype=np.uint8)
    result = ip.convert_and_binarize(image, threshold)
    assert result.tolist() == [expected]
    assert result.dtype == np.uint8


def test_bgr_conversion():
    image = np.array([[[255, 0, 0], [0, 0, 255]]], dtype=np.uint8)
    assert ip.convert_and_binarize(image, 50).tolist() == [[0, 255]]

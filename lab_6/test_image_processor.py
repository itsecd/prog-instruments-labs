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


@pytest.fixture
def sample_image():
    return np.array([[[0, 20, 255], [255, 30, 0]]], dtype=np.uint8)


def test_load_image(tmp_path, sample_image):
    path = str(tmp_path / "input.png")
    assert cv2.imwrite(path, sample_image)
    assert np.array_equal(ip.load_image(path), sample_image)


def test_load_invalid_image(tmp_path):
    path = tmp_path / "invalid.png"
    path.write_text("not an image")
    with pytest.raises(ValueError):
        ip.load_image(str(path))


def test_save_image(tmp_path):
    path = str(tmp_path / "output.png")
    image = np.array([[0, 255]], dtype=np.uint8)
    ip.save_image(image, path)
    assert np.array_equal(cv2.imread(path, cv2.IMREAD_GRAYSCALE), image)


def test_save_existing_file(tmp_path, sample_image):
    path = tmp_path / "output.png"
    path.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        ip.save_image(sample_image, str(path))
    assert path.read_bytes() == b"original"


def test_save_failure(tmp_path, sample_image, monkeypatch):
    monkeypatch.setattr(ip.cv2, "imwrite", lambda path, image: False)
    with pytest.raises(ValueError):
        ip.save_image(sample_image, str(tmp_path / "output.png"))

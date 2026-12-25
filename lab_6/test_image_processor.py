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



def test_parse_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py", "-i", "input.png"])
    args = ip.parse_arguments()
    assert (args.input, args.output, args.threshold) == ("input.png", "binary_result.jpg", 127)


def test_parse_custom(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py", "-i", "a.png", "-o", "b.png", "-th", "80"])
    args = ip.parse_arguments()
    assert (args.input, args.output, args.threshold) == ("a.png", "b.png", 80)


def test_parse_missing_input(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py"])
    with pytest.raises(SystemExit) as exc:
        ip.parse_arguments()
    assert exc.value.code == 2


def test_display_comparison(sample_image, monkeypatch):
    ip.plt.switch_backend("Agg")
    calls = []
    monkeypatch.setattr(ip.plt, "show", lambda: calls.append(True))
    binary = ip.convert_and_binarize(sample_image, 127)
    try:
        ip.display_comparison(sample_image, binary, "input.png", 127)
        axes = ip.plt.gcf().axes
        assert len(axes) == 2
        assert "input.png" in axes[0].get_title()
        assert "127" in axes[1].get_title()
        assert np.array_equal(axes[1].images[0].get_array(), binary)
        assert calls == [True]
    finally:
        ip.plt.close("all")


def test_success_message(capsys):
    ip.print_success_message("folder/input.png", "output.png", 127)
    output = capsys.readouterr().out
    assert "input.png" in output
    assert "output.png" in output
    assert "127" in output

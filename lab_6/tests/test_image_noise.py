"""Проверки обработки изображений и интерфейса командной строки."""

import logging
import sys

import numpy as np
import pytest
from PIL import Image

from lab_6.image_noise import main as noise


@pytest.fixture
def rgb_image():
    return np.array([[[0, 100, 255], [10, 20, 30]]], dtype=np.uint8)


@pytest.mark.parametrize("mode,pixel,expected", [
    ("RGB", (12, 34, 56), (12, 34, 56)),
    ("L", 80, (80, 80, 80)),
    ("RGBA", (10, 20, 30, 40), (10, 20, 30)),
])
def test_load_image_converts_to_rgb(tmp_path, mode, pixel, expected):
    path = tmp_path / "input.png"
    Image.new(mode, (2, 1), pixel).save(path)
    actual = noise.load_image(str(path))
    assert actual.shape == (1, 2, 3)
    assert tuple(actual[0, 0]) == expected


def test_load_image_missing_file(tmp_path):
    with pytest.raises(ValueError, match="Не удалось загрузить изображение") as error:
        noise.load_image(str(tmp_path / "missing.png"))
    assert isinstance(error.value.__cause__, OSError)


def test_get_image_size(rgb_image):
    assert noise.get_image_size(rgb_image) == (1, 2, 3)


def test_zero_noise_preserves_pixels_without_mutating_input(rgb_image):
    original = rgb_image.copy()
    result = noise.add_white_noise(rgb_image, 0)
    np.testing.assert_array_equal(result, original)
    np.testing.assert_array_equal(rgb_image, original)
    assert result.dtype == np.uint8
    assert result is not rgb_image


def test_noise_is_scaled_and_clipped(monkeypatch, rgb_image):
    calls = []

    def fake_normal(mean, std, shape):
        calls.append((mean, std, shape))
        return np.array([[[-100, 200, 100], [3, -40, 4]]], dtype=float)

    monkeypatch.setattr(noise.np.random, "normal", fake_normal)
    actual = noise.add_white_noise(rgb_image, 0.2)
    assert calls == [(0, 51, rgb_image.shape)]
    np.testing.assert_array_equal(actual, [[[0, 255, 255], [13, 0, 34]]])
    assert actual.dtype == np.uint8


def test_save_and_load_round_trip(tmp_path, rgb_image):
    path = tmp_path / "result.png"
    noise.save_image(rgb_image, str(path))
    np.testing.assert_array_equal(noise.load_image(str(path)), rgb_image)


def test_display_uses_both_images_and_closes_figure(monkeypatch, rgb_image):
    class Axis:
        def __init__(self):
            self.image = None
            self.title = None
            self.axis_state = None

        def imshow(self, image):
            self.image = image

        def set_title(self, title):
            self.title = title

        def axis(self, state):
            self.axis_state = state

    axes = [Axis(), Axis()]
    figure = object()
    calls = []
    monkeypatch.setattr(noise.plt, "subplots", lambda *a, **kw: (figure, axes))
    monkeypatch.setattr(noise.plt, "suptitle", lambda title: calls.append(("title", title)))
    monkeypatch.setattr(noise.plt, "tight_layout", lambda: calls.append(("layout",)))
    monkeypatch.setattr(noise.plt, "show", lambda: calls.append(("show",)))
    monkeypatch.setattr(noise.plt, "close", lambda fig: calls.append(("close", fig)))
    processed = rgb_image.copy()
    noise.display_images(rgb_image, processed, "Тест")
    assert axes[0].image is rgb_image and axes[1].image is processed
    assert [axis.title for axis in axes] == ["Оригинал", "С белым шумом"]
    assert [axis.axis_state for axis in axes] == ["off", "off"]
    assert calls == [("title", "Тест"), ("layout",), ("show",), ("close", figure)]


def test_configure_logging_writes_file(tmp_path):
    path = tmp_path / "events.log"
    noise.configure_logging("INFO", path)
    logging.getLogger("test_image_noise").info("test event")
    for handler in logging.getLogger().handlers:
        handler.flush()
    assert "test event" in path.read_text(encoding="utf-8")


def test_main_processes_file_without_display(monkeypatch, tmp_path, rgb_image, capsys):
    input_path, output_path = tmp_path / "in.png", tmp_path / "out.png"
    Image.fromarray(rgb_image).save(input_path)
    monkeypatch.setattr(sys, "argv", ["main", str(input_path), str(output_path), "--noise-level", "0", "--no-display"])
    monkeypatch.setattr(noise, "display_images", lambda *args: pytest.fail("display must be disabled"))
    assert noise.main() == 0
    np.testing.assert_array_equal(np.array(Image.open(output_path)), rgb_image)
    assert "2x1" in capsys.readouterr().out


@pytest.mark.parametrize("level", ["-0.1", "1.1"])
def test_main_rejects_invalid_noise_level(monkeypatch, tmp_path, level):
    output = tmp_path / "out.png"
    monkeypatch.setattr(sys, "argv", ["main", "missing.png", str(output), "--noise-level", level])
    assert noise.main() == 2
    assert not output.exists()


def test_main_returns_error_when_input_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["main", str(tmp_path / "missing.png"), str(tmp_path / "out.png"), "--no-display"])
    assert noise.main() == 1


def test_main_returns_error_when_log_file_cannot_be_opened(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv", ["main", "in.png", "out.png", "--log-file", str(tmp_path / "missing" / "app.log")])
    assert noise.main() == 1
    assert "Не удалось открыть файл журнала" in capsys.readouterr().err

import logging

import numpy as np
import pytest

from lab_6 import image_processor as processor


def test_get_dimensions_for_color_image():
    image = np.zeros((4, 5, 3), dtype=np.uint8)

    assert processor.get_dimensions(image) == (4, 5, 3)


def test_get_dimensions_for_grayscale_image():
    image = np.zeros((4, 5), dtype=np.uint8)

    assert processor.get_dimensions(image) == (4, 5, 1)


def test_is_color_image_for_three_channels():
    image = np.zeros((2, 3, 3), dtype=np.uint8)

    assert processor.is_color_image(image)


def test_grayscale_image_is_not_color():
    image = np.zeros((2, 3), dtype=np.uint8)

    assert not processor.is_color_image(image)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("RGB", [30, 20, 10]),
        ("RBG", [30, 10, 20]),
        ("GRB", [20, 30, 10]),
        ("GBR", [20, 10, 30]),
        ("BRG", [10, 30, 20]),
        ("BGR", [10, 20, 30]),
    ],
)
def test_swap_channels_supports_all_modes(mode, expected):
    image = np.array([[[10, 20, 30]]], dtype=np.uint8)

    result = processor.swap_channels(image, mode)

    assert result[0, 0].tolist() == expected


def test_swap_channels_returns_copy_for_grayscale():
    image = np.array([[10, 20]], dtype=np.uint8)

    result = processor.swap_channels(image)

    assert np.array_equal(result, image)
    assert result is not image


def test_unknown_mode_logs_warning_and_uses_rgb(caplog):
    image = np.array([[[10, 20, 30]]], dtype=np.uint8)
    caplog.set_level(logging.WARNING)

    result = processor.swap_channels(image, "UNKNOWN")

    assert result[0, 0].tolist() == [30, 20, 10]
    assert "Неизвестный режим" in caplog.text


def test_prepare_output_path_adds_jpg_when_extension_is_missing(tmp_path):
    output_path = tmp_path / "result"

    result = processor.prepare_output_path(output_path)

    assert result == tmp_path / "result.jpg"


def test_prepare_output_path_keeps_supported_extension(tmp_path):
    output_path = tmp_path / "result.PNG"

    result = processor.prepare_output_path(output_path)

    assert result == output_path


def test_load_image_reads_existing_file_with_opencv(tmp_path, monkeypatch):
    input_path = tmp_path / "input.png"
    input_path.touch()
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    received_paths = []

    def fake_imread(path):
        received_paths.append(path)
        return image

    monkeypatch.setattr(processor.cv2, "imread", fake_imread)

    result = processor.load_image(input_path)

    assert result is image
    assert received_paths == [str(input_path)]


def test_load_image_raises_for_missing_file(tmp_path):
    input_path = tmp_path / "missing.png"

    with pytest.raises(FileNotFoundError):
        processor.load_image(input_path)


def test_load_image_raises_when_opencv_cannot_decode_file(
    tmp_path, monkeypatch
):
    input_path = tmp_path / "broken.png"
    input_path.touch()
    monkeypatch.setattr(processor.cv2, "imread", lambda _path: None)

    with pytest.raises(OSError, match="Не удалось загрузить"):
        processor.load_image(input_path)


def test_save_image_uses_opencv_to_write_result(tmp_path, monkeypatch):
    output_path = tmp_path / "result.png"
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    converted_image = np.ones((2, 2, 3), dtype=np.uint8)
    written = {}

    def fake_cvt_color(source, code):
        assert source is image
        assert code == processor.cv2.COLOR_RGB2BGR
        return converted_image

    def fake_imwrite(path, result):
        written["path"] = path
        written["image"] = result
        return True

    monkeypatch.setattr(processor.cv2, "cvtColor", fake_cvt_color)
    monkeypatch.setattr(processor.cv2, "imwrite", fake_imwrite)

    processor.save_image(output_path, image, "RGB")

    assert written["path"] == str(output_path)
    assert written["image"] is converted_image


def test_save_image_raises_when_opencv_write_fails(tmp_path, monkeypatch):
    output_path = tmp_path / "result.png"
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    monkeypatch.setattr(processor.cv2, "imwrite", lambda *_args: False)

    with pytest.raises(OSError, match="Не удалось сохранить"):
        processor.save_image(output_path, image, "BGR")


def test_to_rgb_converts_color_image():
    image = np.array([[[10, 20, 30]]], dtype=np.uint8)

    result = processor.to_rgb(image)

    assert result[0, 0].tolist() == [30, 20, 10]
def test_log_dimensions_writes_color_image_size(caplog):
    image = np.zeros((3, 4, 3), dtype=np.uint8)
    caplog.set_level(logging.INFO, logger=processor.LOGGER.name)

    processor.log_dimensions(image)

    assert "Размер изображения: 4x3, каналов: 3" in caplog.text


def test_log_dimensions_writes_grayscale_image_size(caplog):
    image = np.zeros((3, 4), dtype=np.uint8)
    caplog.set_level(logging.INFO, logger=processor.LOGGER.name)

    processor.log_dimensions(image)

    assert "Размер изображения: 4x3, каналов: 1 (grayscale)" in caplog.text


def test_to_rgb_returns_grayscale_image_unchanged():
    image = np.zeros((2, 2), dtype=np.uint8)

    result = processor.to_rgb(image)

    assert result is image


def test_display_result_draws_both_images(monkeypatch):
    plot_calls = {}

    class FakeAxis:
        def imshow(self, image):
            self.image = image

        def set_title(self, title):
            self.title = title

        def axis(self, value):
            self.axis_value = value

    axes = [FakeAxis(), FakeAxis()]

    monkeypatch.setattr(
        processor.plt,
        "subplots",
        lambda *_args, **_kwargs: (None, axes),
    )
    monkeypatch.setattr(
        processor.plt,
        "suptitle",
        lambda title, **_kwargs: plot_calls.update(suptitle=title),
    )
    monkeypatch.setattr(
        processor.plt,
        "tight_layout",
        lambda: plot_calls.update(tight_layout=True),
    )
    monkeypatch.setattr(
        processor.plt,
        "show",
        lambda: plot_calls.update(show=True),
    )

    original = np.zeros((2, 2), dtype=np.uint8)
    result = np.ones((2, 2), dtype=np.uint8)

    processor.display_result(original, result, "RGB")

    assert axes[0].image is original
    assert axes[1].image is result
    assert axes[0].title == "Исходное изображение"
    assert axes[1].title == "После замены каналов (RGB)"
    assert axes[0].axis_value == "off"
    assert plot_calls["show"] is True


def test_parse_args_reads_command_line_values(monkeypatch):
    monkeypatch.setattr(
        processor.sys,
        "argv",
        [
            "image_processor.py",
            "-i",
            "input.png",
            "-o",
            "output.png",
            "-m",
            "BRG",
        ],
    )

    args = processor.parse_args()

    assert args.input == processor.Path("input.png")
    assert args.output == processor.Path("output.png")
    assert args.mode == "BRG"


def test_parse_args_uses_default_output_and_mode(monkeypatch):
    monkeypatch.setattr(
        processor.sys,
        "argv",
        ["image_processor.py", "--input", "input.png"],
    )

    args = processor.parse_args()

    assert args.output == processor.Path("result_image.jpg")
    assert args.mode == "RGB"


def test_log_run_info_records_arguments(caplog):
    args = processor.argparse.Namespace(
        input=processor.Path("input.png"),
        output=processor.Path("output.png"),
        mode="RGB",
    )
    caplog.set_level(logging.INFO, logger=processor.LOGGER.name)

    processor.log_run_info(args)

    assert "input.png" in caplog.text
    assert "output.png" in caplog.text
    assert "RGB" in caplog.text


def test_main_returns_zero_when_processing_succeeds(monkeypatch):
    args = processor.argparse.Namespace(
        input=processor.Path("input.png"),
        output=processor.Path("output.png"),
        mode="RGB",
    )
    image = np.zeros((2, 2, 3), dtype=np.uint8)

    monkeypatch.setattr(processor, "setup_logging", lambda: None)
    monkeypatch.setattr(processor, "parse_args", lambda: args)
    monkeypatch.setattr(processor, "load_image", lambda _path: image)
    monkeypatch.setattr(processor, "log_dimensions", lambda _image: None)
    monkeypatch.setattr(
        processor,
        "swap_channels",
        lambda source, _mode: source,
    )
    monkeypatch.setattr(
        processor,
        "prepare_output_path",
        lambda path: path,
    )
    monkeypatch.setattr(processor, "save_image", lambda *_args: None)
    monkeypatch.setattr(processor, "display_result", lambda *_args: None)

    assert processor.main() == 0


def test_main_returns_one_when_loading_fails(monkeypatch, caplog):
    args = processor.argparse.Namespace(
        input=processor.Path("missing.png"),
        output=processor.Path("output.png"),
        mode="RGB",
    )

    def fail_to_load(_path):
        raise FileNotFoundError("Файл не найден")

    monkeypatch.setattr(processor, "setup_logging", lambda: None)
    monkeypatch.setattr(processor, "parse_args", lambda: args)
    monkeypatch.setattr(processor, "load_image", fail_to_load)
    caplog.set_level(logging.ERROR, logger=processor.LOGGER.name)

    assert processor.main() == 1
    assert "Не удалось обработать изображение" in caplog.text


def test_setup_logging_configures_console_and_file(monkeypatch, tmp_path):
    captured = {}
    log_path = tmp_path / "test.log"

    monkeypatch.setattr(processor, "LOG_FILE", log_path)
    monkeypatch.setattr(
        processor.logging,
        "basicConfig",
        lambda **kwargs: captured.update(kwargs),
    )

    processor.setup_logging()

    handlers = captured["handlers"]
    assert captured["level"] == logging.INFO
    assert any(type(handler) is logging.StreamHandler for handler in handlers)
    assert any(isinstance(handler, logging.FileHandler) for handler in handlers)

    for handler in handlers:
        handler.close()
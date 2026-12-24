import argparse
from unittest.mock import MagicMock

import numpy as np
import pytest

import lab3_var1 as app 

def make_args(input_dir="in", output_dir="out", width=100, height=100, show=False):
    return argparse.Namespace(
        input_dir=input_dir, output_dir=output_dir,
        width=width, height=height, show=show,
    )


@pytest.mark.parametrize("w, h", [(0, 100), (100, 0), (-5, 10)])
def test_validate_args_invalid(w, h):
    args = make_args(width=w, height=h)
    with pytest.raises(ValueError):
        app.validate_args(args)


@pytest.mark.parametrize("w, h", [(1, 1), (100, 200), (9999, 9999)])
def test_validate_args_valid(w, h):
    args = make_args(width=w, height=h)
    app.validate_args(args)  # не должно бросать


def test_process_image_success(monkeypatch, tmp_path, color_image):
    monkeypatch.setattr(app.cv2, "imread", lambda p: color_image)
    monkeypatch.setattr(app.cv2, "imwrite", lambda p, img: True)

    out = tmp_path / "out"
    out.mkdir()
    result = app.process_image("src.jpg", str(out), 50, 50, show=False)
    assert result is not None
    assert result.endswith("_cropped.jpg")


def test_process_image_load_failure(monkeypatch):
    monkeypatch.setattr(app.cv2, "imread", lambda p: None)
    result = app.process_image("missing.jpg", "out", 50, 50)
    assert result is None


def test_process_image_calls_show(monkeypatch, tmp_path, color_image):
    show_mock = MagicMock()
    monkeypatch.setattr(app, "show_comparison", show_mock)
    monkeypatch.setattr(app.cv2, "imread", lambda p: color_image)
    monkeypatch.setattr(app.cv2, "imwrite", lambda p, img: True)

    app.process_image("x.jpg", str(tmp_path), 10, 10, show=True)
    show_mock.assert_called_once()


def test_parse_args(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["prog", "-i", "in", "-o", "out", "-w", "50", "-H", "60"],
    )
    args = app.parse_args()
    assert args.input_dir == "in"
    assert args.output_dir == "out"
    assert args.width == 50
    assert args.height == 60
    assert args.show is False
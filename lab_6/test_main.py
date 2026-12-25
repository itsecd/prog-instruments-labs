import argparse
import cv2
import numpy as np
import pytest
import main


def test_main_success(tmp_path, monkeypatch, capsys):
    source = str(tmp_path / "input.png")
    target = str(tmp_path / "output.png")
    image = np.array([[[0, 0, 0], [255, 255, 255]]], dtype=np.uint8)
    assert cv2.imwrite(source, image)
    monkeypatch.setattr(main, "parse_arguments", lambda: argparse.Namespace(input=source, output=target, threshold=127))
    calls = []
    monkeypatch.setattr(main, "display_comparison", lambda original, binary, path, threshold: calls.append((path, threshold)))
    main.main()
    assert cv2.imread(target, cv2.IMREAD_GRAYSCALE).tolist() == [[0, 255]]
    assert calls == [(source, 127)]
    assert "успешно сохранено" in capsys.readouterr().out


@pytest.mark.parametrize("error, message", [
    (FileNotFoundError, "Ошибка файла:"),
    (FileExistsError, "Ошибка:"),
    (ValueError, "Ошибка значения:"),
    (RuntimeError, "Неожиданная ошибка:"),
])
def test_main_errors(monkeypatch, capsys, error, message):
    monkeypatch.setattr(main, "parse_arguments", lambda: argparse.Namespace(input="a.png", output="b.png", threshold=127))
    def fail(*args):
        raise error("test error")
    monkeypatch.setattr(main, "validate_arguments", fail)
    main.main()
    assert message + " test error" in capsys.readouterr().out

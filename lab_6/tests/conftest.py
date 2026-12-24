import sys
from pathlib import Path

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def color_image():
    """Цветное изображение 100x200 (height x width)."""
    return np.zeros((100, 200, 3), dtype=np.uint8)


@pytest.fixture
def grayscale_image():
    """Чёрно-белое изображение 50x80."""
    return np.zeros((50, 80), dtype=np.uint8)


@pytest.fixture
def image_dir(tmp_path):
    """Временная директория с несколькими файлами изображений и посторонними файлами."""
    (tmp_path / "a.jpg").write_bytes(b"fake")
    (tmp_path / "b.png").write_bytes(b"fake")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.jpeg").write_bytes(b"fake")
    (tmp_path / "notes.txt").write_text("not an image")
    return tmp_path
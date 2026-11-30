
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope="session")
def qapp():
    """Создаёт приложение Qt для выполнения тестов."""
    app = QApplication.instance()

    if app is None:
        app = QApplication([])

    yield app

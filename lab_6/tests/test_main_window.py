import os
import pytest
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox

try:
    import main_window as mw_module
    from main_window import MainWindow
except ImportError:
    import lab_6.main_window as mw_module
    from lab_6.main_window import MainWindow


@pytest.fixture(scope="module")
def qapp():
    """Создает один экземпляр QApplication для тестов окна."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _patch_valid_pixmap(monkeypatch):
    """Подменяет QPixmap на валидный объект QPixmap, чтобы не падать на фейковых байтах."""
    dummy_pixmap = QPixmap(16, 16)
    monkeypatch.setattr(mw_module, "QPixmap", lambda *_args, **_kwargs: dummy_pixmap)


def test_main_window_initial_state(qapp):
    """Тест начального состояния кнопок и счетчика главного окна."""
    window = MainWindow()
    assert window.windowTitle() == "Просмотр датасета изображений"
    assert window.counter_label.text() == "0 / 0"
    assert window.btn_prev.isEnabled() is False
    assert window.btn_next.isEnabled() is False


def test_select_folder_and_navigate_previous_and_next(qapp, tmp_path, monkeypatch):
    """Тест выбора папки с моком QFileDialog и последовательной навигации."""
    for name in ["1.png", "2.png", "3.png"]:
        (tmp_path / name).write_bytes(b"test")

    monkeypatch.setattr(
        QFileDialog,
        "getExistingDirectory",
        staticmethod(lambda *args, **kwargs: str(tmp_path)),
    )
    _patch_valid_pixmap(monkeypatch)

    window = MainWindow()
    window._select_folder()

    assert window.counter_label.text() == "1 / 3"
    assert window.current_image_path == str(tmp_path / "1.png")

    window._show_next()
    assert window.counter_label.text() == "2 / 3"
    assert window.current_image_path == str(tmp_path / "2.png")

    window._show_previous()
    assert window.counter_label.text() == "1 / 3"
    assert window.current_image_path == str(tmp_path / "1.png")


def test_select_empty_folder_shows_error_message(qapp, tmp_path, monkeypatch):
    """Тест показа ошибки при выборе пустой папки с моком QMessageBox."""
    monkeypatch.setattr(
        QFileDialog,
        "getExistingDirectory",
        staticmethod(lambda *args, **kwargs: str(tmp_path)),
    )
    error_calls = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        staticmethod(lambda parent, title, msg: error_calls.append((title, msg))),
    )

    window = MainWindow()
    window._select_folder()

    assert len(error_calls) == 1
    assert "нет изображений" in error_calls[0][1]
    assert window.status_label.text() == "Ошибка"


def test_select_annotation_loads_records(qapp, tmp_path, monkeypatch):
    """Тест загрузки датасета через файл аннотации."""
    img = tmp_path / "sample.png"
    img.write_bytes(b"img")
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("path\nsample.png\n", encoding="utf-8")

    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *args, **kwargs: (str(csv_path), "CSV файлы (*.csv)")),
    )
    _patch_valid_pixmap(monkeypatch)

    window = MainWindow()
    window._select_annotation()

    assert window.counter_label.text() == "1 / 1"
    assert window.current_image_path == str(img)
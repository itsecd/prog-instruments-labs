
import pytest

from lab_6 import main_window
from lab_6.main_window import MainWindow
from lab_6.dataset_iterator import DatasetIterator


@pytest.fixture
def window(qapp):
    """Создаёт главное окно для тестирования."""
    result = MainWindow()
    yield result
    result.close()


class FakeDatasetIterator:
    """Заглушка итератора для проверки методов главного окна."""

    def __init__(self, folder_path=None, annotation_file=None):
        self.paths = ["image1.jpg", "image2.jpg"]
        self.current_index = 0

    def __len__(self):
        return len(self.paths)

    def has_next(self):
        return self.current_index < len(self.paths)

    def has_previous(self):
        return self.current_index > 1

    def __next__(self):
        if not self.has_next():
            raise StopIteration

        path = self.paths[self.current_index]
        self.current_index += 1
        return path

    def get_current_index(self):
        return self.current_index

    def get_previous_image(self):
        if self.has_previous():
            return self.paths[self.current_index - 2]
        return None

    def reset(self):
        self.current_index = 0


def test_window_initial_state(window):
    """Проверяет начальное состояние главного окна."""
    assert window.windowTitle() == "Просмотр датасета изображений"
    assert window.dataset_iterator is None
    assert window.current_image_path is None
    assert window.btn_next.isEnabled() is False
    assert window.btn_prev.isEnabled() is False
    assert window.counter_label.text() == "0 / 0"


def test_select_folder_cancelled(window, monkeypatch):
    """Проверяет отмену выбора папки."""
    monkeypatch.setattr(
        main_window.QFileDialog,
        "getExistingDirectory",
        lambda *args: "",
    )

    window._select_folder()

    assert window.dataset_iterator is None


def test_select_folder_success(window, monkeypatch):
    """Проверяет успешный выбор папки."""
    monkeypatch.setattr(
        main_window.QFileDialog,
        "getExistingDirectory",
        lambda *args: "test_folder",
    )
    monkeypatch.setattr(
        main_window,
        "DatasetIterator",
        FakeDatasetIterator,
    )

    initialized = []
    monkeypatch.setattr(
        window,
        "_initialize_viewer",
        lambda: initialized.append(True),
    )

    window._select_folder()

    assert isinstance(window.dataset_iterator, FakeDatasetIterator)
    assert initialized == [True]


def test_select_folder_error(window, monkeypatch):
    """Проверяет обработку ошибки при выборе папки."""
    monkeypatch.setattr(
        main_window.QFileDialog,
        "getExistingDirectory",
        lambda *args: "bad_folder",
    )

    def raise_error(**kwargs):
        raise OSError("Ошибка чтения папки")

    monkeypatch.setattr(
        main_window,
        "DatasetIterator",
        raise_error,
    )

    errors = []
    monkeypatch.setattr(
        window,
        "_show_error",
        lambda message: errors.append(message),
    )

    window._select_folder()

    assert len(errors) == 1
    assert "Ошибка загрузки папки" in errors[0]


def test_select_annotation_success(window, monkeypatch):
    """Проверяет успешный выбор CSV-файла."""
    monkeypatch.setattr(
        main_window.QFileDialog,
        "getOpenFileName",
        lambda *args: ("annotation.csv", "CSV (*.csv)"),
    )
    monkeypatch.setattr(
        main_window,
        "DatasetIterator",
        FakeDatasetIterator,
    )

    initialized = []
    monkeypatch.setattr(
        window,
        "_initialize_viewer",
        lambda: initialized.append(True),
    )

    window._select_annotation()

    assert isinstance(window.dataset_iterator, FakeDatasetIterator)
    assert initialized == [True]


def test_select_annotation_cancelled(window, monkeypatch):
    """Проверяет отмену выбора CSV-файла."""
    monkeypatch.setattr(
        main_window.QFileDialog,
        "getOpenFileName",
        lambda *args: ("", ""),
    )

    window._select_annotation()

    assert window.dataset_iterator is None


def test_initialize_viewer_with_empty_dataset(window, monkeypatch):
    """Проверяет обработку пустого датасета."""
    window.dataset_iterator = []

    errors = []
    monkeypatch.setattr(
        window,
        "_show_error",
        lambda message: errors.append(message),
    )

    window._initialize_viewer()

    assert errors == ["Нет изображений для отображения"]


def test_initialize_viewer_with_images(window, monkeypatch):
    """Проверяет инициализацию просмотрщика с изображениями."""
    window.dataset_iterator = FakeDatasetIterator()

    displayed = []
    monkeypatch.setattr(
        window,
        "_show_next",
        lambda: displayed.append(True),
    )

    window._initialize_viewer()

    assert window.btn_next.isEnabled() is True
    assert window.btn_prev.isEnabled() is True
    assert window.status_label.text() == "Загружено: 2 изображений"
    assert displayed == [True]


def test_show_next_displays_image(window, monkeypatch):
    """Проверяет переход к следующему изображению."""
    window.dataset_iterator = FakeDatasetIterator()

    displayed = []
    monkeypatch.setattr(
        window,
        "_display_image",
        lambda path: displayed.append(path),
    )

    window._show_next()

    assert displayed == ["image1.jpg"]
    assert window.dataset_iterator.get_current_index() == 1


def test_show_next_without_dataset(window, monkeypatch):
    """Проверяет, что без датасета переход не выполняется."""
    displayed = []
    monkeypatch.setattr(
        window,
        "_display_image",
        lambda path: displayed.append(path),
    )

    window._show_next()

    assert displayed == []


def test_show_previous_displays_previous_image(window, monkeypatch):
    """Проверяет переход к предыдущему изображению."""
    window.dataset_iterator = FakeDatasetIterator()
    next(window.dataset_iterator)
    next(window.dataset_iterator)

    displayed = []
    monkeypatch.setattr(
        window,
        "_display_image",
        lambda path: displayed.append(path),
    )

    window._show_previous()

    assert displayed == ["image1.jpg"]


def test_show_previous_without_previous_image(window, monkeypatch):
    """Проверяет отсутствие перехода назад в начале датасета."""
    window.dataset_iterator = FakeDatasetIterator()
    displayed = []

    monkeypatch.setattr(
        window,
        "_display_image",
        lambda path: displayed.append(path),
    )

    window._show_previous()

    assert displayed == []


def test_display_invalid_image(window):
    """Проверяет обработку изображения, которое невозможно загрузить."""
    window.dataset_iterator = FakeDatasetIterator()

    window._display_image("nonexistent_image.jpg")

    assert window.current_image_path == "nonexistent_image.jpg"
    assert window.image_label.text() == "Ошибка загрузки изображения"


def test_show_error(window, monkeypatch):
    """Проверяет показ сообщения об ошибке и изменение статуса."""
    messages = []

    monkeypatch.setattr(
        main_window.QMessageBox,
        "critical",
        lambda *args: messages.append(args[2]),
    )

    window._show_error("Тестовая ошибка")

    assert messages == ["Тестовая ошибка"]
    assert window.status_label.text() == "Ошибка"

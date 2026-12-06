import csv
import os
import pytest

try:
    from dataset_iterator import DatasetIterator
except ImportError:
    from lab_6.dataset_iterator import DatasetIterator


@pytest.mark.parametrize(
    "filenames,expected_count",
    [
        (["b.png", "a.jpg", "notes.txt", "c.JPEG"], 3),
        (["readme.md", "archive.zip"], 0),
        ([], 0),
    ],
)
def test_load_from_folder_filters_supported_formats(tmp_path, filenames, expected_count):
    """Параметризованный тест загрузки изображений из папки с фильтрацией форматов."""
    for name in filenames:
        (tmp_path / name).write_bytes(b"fake-image-bytes")

    iterator = DatasetIterator(folder_path=str(tmp_path))

    assert len(iterator) == expected_count
    if expected_count > 0:
        assert iterator.has_next() is True
        first_path = next(iterator)
        assert first_path.endswith("a.jpg")
        assert iterator.get_current_index() == 1


def test_load_from_annotation_supports_absolute_and_relative_paths(tmp_path):
    """Тест загрузки путей из CSV-аннотации (абсолютных и относительных)."""
    images_dir = tmp_path / "imgs"
    images_dir.mkdir()
    img1 = images_dir / "img1.png"
    img2 = tmp_path / "img2.jpg"
    img1.write_bytes(b"img1")
    img2.write_bytes(b"img2")

    csv_file = tmp_path / "annotations.csv"
    with open(csv_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label"])
        writer.writerow(["imgs/img1.png", "cat"])
        writer.writerow([str(img2), "dog"])
        writer.writerow(["missing_file.png", "bird"])

    iterator = DatasetIterator(annotation_file=str(csv_file))

    assert len(iterator) == 2
    assert os.path.normpath(next(iterator)) == os.path.normpath(str(img1))
    assert os.path.normpath(next(iterator)) == os.path.normpath(str(img2))
    assert iterator.has_next() is False
    with pytest.raises(StopIteration):
        next(iterator)


def test_navigation_index_and_iter_reset(tmp_path):
    """Тест навигации вперед/назад, получения текущего элемента и сброса итератора."""
    for idx in range(3):
        (tmp_path / f"pic_{idx}.png").write_bytes(b"data")

    iterator = DatasetIterator(folder_path=str(tmp_path))
    assert iterator.get_current_image() == ""
    assert iterator.has_previous() is False

    p1 = next(iterator)
    p2 = next(iterator)
    assert iterator.get_current_index() == 2
    assert iterator.has_previous() is True
    assert iterator.get_current_image() == p2

    iterator.current_index = 1
    assert iterator.get_current_image() == p1

    iter(iterator)
    assert iterator.get_current_index() == 0
    assert next(iterator) == p1


def test_load_from_folder_monkeypatch_raises_on_os_error(monkeypatch):
    """Тест обработки ошибки при чтении директории через monkeypatch."""
    def fake_listdir(_path):
        raise PermissionError("Доступ запрещен")

    monkeypatch.setattr("os.listdir", fake_listdir)

    with pytest.raises(Exception, match="Ошибка загрузки папки"):
        DatasetIterator(folder_path="/forbidden/path")


def test_load_from_annotation_empty_file_does_not_fail(tmp_path):
    """Тест пустого CSV-файла без заголовка."""
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")

    iterator = DatasetIterator(annotation_file=str(empty_csv))
    assert len(iterator) == 0
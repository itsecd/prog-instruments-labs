
import csv

import pytest

from lab_6.dataset_iterator import DatasetIterator


@pytest.fixture
def image_folder(tmp_path):
    """Создаёт временную папку с тестовыми изображениями."""
    folder = tmp_path / "images"
    folder.mkdir()

    for filename in (
        "photo1.jpg",
        "photo2.png",
        "photo3.webp",
        "document.txt",
    ):
        (folder / filename).write_text("test data")

    return folder


def test_load_images_from_folder(image_folder):
    dataset = DatasetIterator(folder_path=str(image_folder))

    assert len(dataset) == 3


@pytest.mark.parametrize(
    "extension",
    [".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp",
     ".JPG", ".PNG"],
)
def test_supported_image_extensions(tmp_path, extension):
    folder = tmp_path / "images"
    folder.mkdir()
    (folder / f"photo{extension}").write_text("image")

    dataset = DatasetIterator(folder_path=str(folder))

    assert len(dataset) == 1


def test_ignore_unsupported_files(tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()

    (folder / "document.txt").write_text("text")
    (folder / "data.csv").write_text("data")

    dataset = DatasetIterator(folder_path=str(folder))

    assert len(dataset) == 0


@pytest.mark.parametrize(
    "column",
    ["absolute_path", "relative_path", "path", "file_path"],
)
def test_load_from_csv_columns(tmp_path, column):
    image = tmp_path / "photo.jpg"
    image.write_text("image")

    annotation = tmp_path / "annotation.csv"
    path_value = (
        "photo.jpg" if column == "relative_path" else str(image)
    )

    with open(annotation, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[column])
        writer.writeheader()
        writer.writerow({column: path_value})

    dataset = DatasetIterator(annotation_file=str(annotation))

    assert len(dataset) == 1
    assert dataset.paths[0] == str(image.resolve())


def test_ignore_nonexistent_csv_paths(tmp_path):
    annotation = tmp_path / "annotation.csv"

    with open(annotation, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["path"])
        writer.writeheader()
        writer.writerow({"path": "missing.jpg"})

    dataset = DatasetIterator(annotation_file=str(annotation))

    assert len(dataset) == 0


def test_empty_dataset_for_nonexistent_folder(tmp_path):
    folder = tmp_path / "missing"

    dataset = DatasetIterator(folder_path=str(folder))

    assert len(dataset) == 0
    assert dataset.paths == []


def test_next_returns_images_in_order(image_folder):
    dataset = DatasetIterator(folder_path=str(image_folder))

    expected = dataset.paths.copy()

    assert next(dataset) == expected[0]
    assert next(dataset) == expected[1]
    assert dataset.get_current_index() == 2


def test_stop_iteration(image_folder):
    dataset = DatasetIterator(folder_path=str(image_folder))

    for _ in range(len(dataset)):
        next(dataset)

    with pytest.raises(StopIteration):
        next(dataset)


def test_has_next_and_has_previous(image_folder):
    dataset = DatasetIterator(folder_path=str(image_folder))

    assert dataset.has_next() is True
    assert dataset.has_previous() is False

    next(dataset)

    assert dataset.has_next() is True
    assert dataset.has_previous() is False

    next(dataset)

    assert dataset.has_next() is True
    assert dataset.has_previous() is True


def test_get_previous_image(image_folder):
    dataset = DatasetIterator(folder_path=str(image_folder))

    first = next(dataset)
    next(dataset)

    assert dataset.get_previous_image() == first


def test_get_previous_image_at_start(image_folder):
    dataset = DatasetIterator(folder_path=str(image_folder))

    assert dataset.get_previous_image() is None


def test_reset_iterator(image_folder):
    dataset = DatasetIterator(folder_path=str(image_folder))

    next(dataset)
    next(dataset)
    dataset.reset()

    assert dataset.get_current_index() == 0
    assert dataset.has_next() is True
    assert dataset.has_previous() is False


def test_iter_resets_iterator(image_folder):
    dataset = DatasetIterator(folder_path=str(image_folder))

    next(dataset)
    next(dataset)
    iter(dataset)

    assert dataset.get_current_index() == 0


def test_len_returns_number_of_images(image_folder):
    dataset = DatasetIterator(folder_path=str(image_folder))

    assert len(dataset) == 3


def test_annotation_file_with_empty_path(tmp_path):
    annotation = tmp_path / "annotation.csv"

    with open(annotation, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["path"])
        writer.writeheader()
        writer.writerow({"path": ""})

    dataset = DatasetIterator(annotation_file=str(annotation))

    assert len(dataset) == 0


def test_annotation_file_with_multiple_path_columns(tmp_path):
    image1 = tmp_path / "first.jpg"
    image2 = tmp_path / "second.jpg"
    image1.write_text("image 1")
    image2.write_text("image 2")

    annotation = tmp_path / "annotation.csv"

    with open(annotation, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["absolute_path", "path"],
        )
        writer.writeheader()
        writer.writerow({
            "absolute_path": str(image1),
            "path": str(image2),
        })

    dataset = DatasetIterator(annotation_file=str(annotation))

    assert len(dataset) == 1
    assert dataset.paths[0] == str(image1.resolve())

import pytest
import os
import csv
from datetime import date
from unittest.mock import patch, MagicMock

from image import parse_date_range, ImageIterator, create_annotation_csv, download_horse_images


# 1. Параметризованный тест парсинга дат
@pytest.mark.parametrize("date_str, expected", [
    ("2023-01-01-2023-12-31", [date(2023, 1, 1), date(2023, 12, 31)]),
    ("2000-05-15-2000-05-16", [date(2000, 5, 15), date(2000, 5, 16)]),
])
def test_parse_date_range_success(date_str, expected):
    assert parse_date_range(date_str) == expected


# 2. Ошибка при неверном формате
def test_parse_date_range_invalid_length():
    with pytest.raises(ValueError, match="Invalid date format"):
        parse_date_range("2023-01-01")


# 3. Ошибка при несуществующей дате
def test_parse_date_range_invalid_date():
    with pytest.raises(ValueError):
        parse_date_range("2023-13-01-2023-12-31")


# 4. Мок-тест для ImageIterator
@patch("image.os.listdir")
def test_image_iterator_directory(mock_listdir):
    mock_listdir.return_value = ["image1.jpg", "image2.png", "text.txt"]
    iterator = ImageIterator("/fake/path")
    paths = list(iterator)
    assert len(paths) == 2
    assert "image1.jpg" in paths[0]


# 5. Проверка ошибки типа в ImageIterator
def test_image_iterator_wrong_type():
    with pytest.raises(TypeError):
        ImageIterator(12345)


# 6. Тест на создание CSV файла
def test_create_annotation_csv(tmp_path):
    test_dir = tmp_path / "images"
    test_dir.mkdir()
    annotation_file = tmp_path / "test.csv"

    create_annotation_csv(["img1.jpg"], str(annotation_file), str(test_dir))

    assert os.path.exists(annotation_file)
    with open(annotation_file, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
        assert reader[0] == ["Absolute Path", "Relative Path"]
        assert "img1.jpg" in reader[1][1]


# 7. Мок-тест функции скачивания
@patch("image.GoogleImageCrawler")
@patch("image.os.listdir")
@patch("image.os.makedirs")
@patch("image.time.sleep")
def test_download_horse_images_mock(mock_sleep, mock_makedirs, mock_listdir, mock_crawler):
    mock_listdir.return_value = []
    mock_crawler_instance = MagicMock()
    mock_crawler.return_value = mock_crawler_instance

    download_horse_images(
        start=date(2023, 1, 1), end=date(2023, 1, 2),
        directory="/fake/dir", count=1, keywords=["test"]
    )
    mock_crawler_instance.crawl.assert_called_once()
    assert mock_makedirs.called


# 8. Тест парсинга аргументов командной строки
@patch("sys.argv", ["main.py", "-o", "dir", "-f", "file.csv", "-d", "2023-01-01-2023-01-02", "-c", "10"])
def test_get_args_success():
    from main import get_args
    args = get_args()
    assert args[0] == "dir"
    assert args[3] == "10"
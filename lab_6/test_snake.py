"""Юнит-тесты для модуля snake.py.

Тесты написаны с учётом принципов F.I.R.S.T.:
- Fast: внешние зависимости (icrawler, random) замоканы, файлы создаются в tmp_path;
- Independent / Isolated: каждый тест использует своё временное окружение;
- Repeatable: нет зависимости от сети и состояния файловой системы;
- Self-validating: используются обычные assert;
- Timely: тесты покрывают все ключевые ветки кода.

Структура тестов соответствует AAA (Arrange — Act — Assert).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

'''
Изоляция от внешней зависимости icrawler
Чтобы тесты запускались в CI даже без установленного пакета icrawler,
подставляем минимальную заглушку до импорта snake.
'''
if "icrawler" not in sys.modules:
    icrawler_pkg = types.ModuleType("icrawler")
    builtin_mod = types.ModuleType("icrawler.builtin")

    class _StubBingImageCrawler:
        def __init__(self, *args, **kwargs):
            pass

        def crawl(self, *args, **kwargs):
            pass

    builtin_mod.BingImageCrawler = _StubBingImageCrawler
    icrawler_pkg.builtin = builtin_mod
    sys.modules["icrawler"] = icrawler_pkg
    sys.modules["icrawler.builtin"] = builtin_mod

import snake


# Тесты для normal_colors

@pytest.mark.parametrize(
    ("colors", "expected"),
    [
        pytest.param(["red"], ["red"], id="one_color"),
        pytest.param([" RED ", "Blue", "green"], ["red", "blue", "green"], id="case_and_spaces"),
        pytest.param(
            ["black", "white", "purple", "orange", "yellow"],
            ["black", "white", "purple", "orange", "yellow"],
            id="all_allowed_subset",
        ),
    ],
)
def test_normal_colors_valid(colors: list[str], expected: list[str]) -> None:
    # Arrange
    # colors уже переданы параметрами

    # Act
    result = snake.normal_colors(colors)

    # Assert
    assert result == expected


@pytest.mark.parametrize(
    "invalid_colors",
    [
        pytest.param(["pink"], id="unknown_color"),
        pytest.param(["red", "cyan"], id="mix_valid_and_invalid"),
        pytest.param(["не_цвет"], id="russian_word"),
    ],
)
def test_normal_colors_invalid_raises(invalid_colors: list[str]) -> None:
    # Arrange
    # invalid_colors переданы параметрами

    # Act & Assert
    with pytest.raises(ValueError, match="Таких цветов я не знаю"):
        snake.normal_colors(invalid_colors)

# Тесты для parse_arguments

def test_parse_arguments_valid(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    argv = [
        "snake.py",
        "-c", "RED", " blue ",
        "-t", "15",
        "-o", "out_dir",
        "-a", "my_annotation.csv",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    # Act
    args = snake.parse_arguments()

    # Assert
    assert args.colors == ["RED", " blue "]
    assert args.total_count == 15
    assert args.output_dir == "out_dir"
    assert args.annotation == "my_annotation.csv"


def test_parse_arguments_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    argv = ["snake.py", "--colors", "red", "--total_count", "10"]
    monkeypatch.setattr(sys, "argv", argv)

    # Act
    args = snake.parse_arguments()

    # Assert
    assert args.output_dir == "snake_images"
    assert args.annotation == "annotation.csv"


def test_parse_arguments_missing_required(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    monkeypatch.setattr(sys, "argv", ["snake.py", "-c", "red"])

    # Act & Assert
    with pytest.raises(SystemExit):
        snake.parse_arguments()

# Тесты для download_colorful_snakes

@pytest.mark.parametrize(
    "total_count",
    [
        pytest.param(9, id="below_min"),
        pytest.param(101, id="above_max"),
        pytest.param(0, id="zero"),
        pytest.param(-5, id="negative"),
    ],
)
def test_download_colorful_snakes_invalid_total_count(
    total_count: int, tmp_path: Path
) -> None:
    # Arrange
    output_dir = tmp_path / "snakes"

    # Act & Assert
    with pytest.raises(ValueError, match="от 10 до 100"):
        snake.download_colorful_snakes(["red"], total_count, str(output_dir))


def test_download_colorful_snakes_creates_dirs_and_calls_crawler(
    tmp_path: Path,
) -> None:
    # Arrange
    output_dir = tmp_path / "snakes"
    colors = ["red", "blue"]
    total_count = 10

    # Act
    with (
        patch("snake.BingImageCrawler") as mock_crawler_cls,
        patch("snake.random.randint", return_value=0) as mock_randint,
    ):
        snake.download_colorful_snakes(colors, total_count, str(output_dir))

    # Assert: папки созданы
    assert (output_dir / "red").is_dir()
    assert (output_dir / "blue").is_dir()

    # Assert: конструктор краулера вызван дважды с правильными storage
    assert mock_crawler_cls.call_count == 2
    constructor_calls = mock_crawler_cls.call_args_list
    assert call(storage={"root_dir": str(output_dir / "red")}) in constructor_calls
    assert call(storage={"root_dir": str(output_dir / "blue")}) in constructor_calls

    # Assert: random.randint вызывался total_count - len(colors) раз
    assert mock_randint.call_count == total_count - len(colors)

    # Assert: crawl вызван с распределением [9, 1] (т.к. randint всегда 0)
    crawl_calls = mock_crawler_cls.return_value.crawl.call_args_list
    assert call(keyword="snake red", max_num=9) in crawl_calls
    assert call(keyword="snake blue", max_num=1) in crawl_calls

# Тесты для create_annotation

def test_create_annotation_writes_only_images(tmp_path: Path) -> None:
    # Arrange
    images_dir = tmp_path / "images"
    sub_dir = images_dir / "nested"
    sub_dir.mkdir(parents=True)

    (images_dir / "a.jpg").write_text("img1", encoding="utf-8")
    (images_dir / "b.PNG").write_text("img2", encoding="utf-8")
    (images_dir / "c.jpeg").write_text("img3", encoding="utf-8")
    (images_dir / "d.txt").write_text("not image", encoding="utf-8")
    (sub_dir / "e.jpg").write_text("img4", encoding="utf-8")

    annotation_file = tmp_path / "annotation.csv"

    # Act
    snake.create_annotation(str(images_dir), str(annotation_file))

    # Assert
    assert annotation_file.is_file()

    with open(annotation_file, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))

    assert rows[0] == ["Абсолютный путь", "Относительный путь"]
    # 4 изображения: a.jpg, b.PNG, c.jpeg, nested/e.jpg
    assert len(rows) == 1 + 4

    for abs_path, rel_path in rows[1:]:
        assert os.path.isabs(abs_path)
        assert os.path.exists(abs_path)
        assert rel_path == os.path.relpath(abs_path)

# Тесты для ImageIterator

def _write_annotation(path: Path, rows: list[list[str]]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Абсолютный путь", "Относительный путь"])
        writer.writerows(rows)


def test_image_iterator_iterates_rows(tmp_path: Path) -> None:
    # Arrange
    annotation = tmp_path / "ann.csv"
    expected_rows = [
        ["/abs/path/1.jpg", "rel/1.jpg"],
        ["/abs/path/2.jpg", "rel/2.jpg"],
    ]
    _write_annotation(annotation, expected_rows)

    # Act
    iterator = snake.ImageIterator(str(annotation))
    result = list(iterator)

    # Assert
    assert result == expected_rows


def test_image_iterator_reiteration_resets_index(tmp_path: Path) -> None:
    # Arrange
    annotation = tmp_path / "ann.csv"
    expected_rows = [["/abs/1.jpg", "rel/1.jpg"]]
    _write_annotation(annotation, expected_rows)
    iterator = snake.ImageIterator(str(annotation))

    # Act
    first_pass = list(iterator)
    second_pass = list(iterator)

    # Assert
    assert first_pass == expected_rows
    assert second_pass == expected_rows


def test_image_iterator_missing_file_yields_empty(tmp_path: Path) -> None:
    # Arrange
    missing_file = tmp_path / "does_not_exist.csv"

    # Act
    iterator = snake.ImageIterator(str(missing_file))
    result = list(iterator)

    # Assert
    assert result == []


def test_image_iterator_next_raises_stop_iteration(tmp_path: Path) -> None:
    # Arrange
    annotation = tmp_path / "ann.csv"
    _write_annotation(annotation, [["/abs/1.jpg", "rel/1.jpg"]])
    iterator = iter(snake.ImageIterator(str(annotation)))
    next(iterator)

    # Act & Assert
    with pytest.raises(StopIteration):
        next(iterator)

# Тест для main

def test_main_success_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange
    args = argparse.Namespace(
        colors=["red"],
        total_count=10,
        output_dir=str(tmp_path / "out"),
        annotation=str(tmp_path / "ann.csv"),
    )
    fake_iterator_data = [["/abs/1.jpg", "rel/1.jpg"]]

    with (
        patch("snake.parse_arguments", return_value=args),
        patch("snake.download_colorful_snakes") as mock_download,
        patch("snake.create_annotation") as mock_create,
        patch("snake.ImageIterator", return_value=fake_iterator_data) as mock_iter,
    ):
        # Act
        snake.main()

    # Assert
    mock_download.assert_called_once_with(["red"], 10, str(tmp_path / "out"))
    mock_create.assert_called_once_with(str(tmp_path / "out"), str(tmp_path / "ann.csv"))
    mock_iter.assert_called_once_with(str(tmp_path / "ann.csv"))
    captured = capsys.readouterr()
    assert "1. 1.jpg" in captured.out
    assert "Все изображения скачаны;)" in captured.out


def test_main_handles_exception(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange
    args = argparse.Namespace(
        colors=["red"],
        total_count=10,
        output_dir="out",
        annotation="ann.csv",
    )

    with (
        patch("snake.parse_arguments", return_value=args),
        patch("snake.download_colorful_snakes", side_effect=RuntimeError("boom")),
    ):
        # Act
        snake.main()

    # Assert
    captured = capsys.readouterr()
    assert "Произошла ошибка: boom" in captured.out
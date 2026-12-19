import csv
import pytest
from iterator import FilePathIterator


@pytest.fixture
def create_csv(tmp_path):
    """Фабрика временных CSV-файлов аннотации."""
    def _create(rows, filename="annotation.csv"):
        file_path = tmp_path / filename
        with open(file_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Absolute Path", "Relative Path"])
            writer.writerows(rows)
        return file_path

    return _create


@pytest.mark.parametrize(
    "rows, expected",
    [
        (
            [["/abs/track_1.mp3", "dataset/track_1.mp3"], ["/abs/track_2.mp3", "dataset/track_2.mp3"]],
            ["/abs/track_1.mp3", "/abs/track_2.mp3"],
        ),
        (
            [["/abs/track_1.mp3", "dataset/track_1.mp3"], [], ["/abs/track_2.mp3", "dataset/track_2.mp3"]],
            ["/abs/track_1.mp3", "/abs/track_2.mp3"],
        ),
        (
            [],
            [],
        ),
    ],
)
def test_iterator_loads_csv_rows(create_csv, rows, expected):
    csv_path = create_csv(rows)
    iterator = FilePathIterator(str(csv_path))

    assert iterator.limit == len(expected)
    assert list(iterator) == expected


def test_iterator_protocol_and_stop_iteration(create_csv):
    csv_path = create_csv(
        [
            ["/abs/track_1.mp3", "rel/track_1.mp3"],
            ["/abs/track_2.mp3", "rel/track_2.mp3"],
        ]
    )
    iterator = FilePathIterator(str(csv_path))

    assert iter(iterator) is iterator
    assert next(iterator) == "/abs/track_1.mp3"
    assert next(iterator) == "/abs/track_2.mp3"

    with pytest.raises(StopIteration):
        next(iterator)


def test_iterator_missing_file(tmp_path, capsys):
    missing_path = tmp_path / "missing.csv"
    iterator = FilePathIterator(str(missing_path))

    assert iterator.data == []
    assert iterator.limit == 0
    assert list(iterator) == []
    assert "не найден" in capsys.readouterr().out


def test_iterator_handles_corrupted_encoding(tmp_path, capsys):
    broken_file = tmp_path / "broken.csv"
    broken_file.write_bytes(b"\xff\xfe\x00\x00")

    iterator = FilePathIterator(str(broken_file))

    assert iterator.data == []
    assert iterator.limit == 0
    assert "Ошибка чтения аннотации" in capsys.readouterr().out

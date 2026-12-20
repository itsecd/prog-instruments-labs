import pytest
from file_utils import (
    read_binary_file,
    read_json_file,
    write_binary_file,
    write_json_file,
)


def test_json_round_trip_supports_unicode(tmp_path):
    path = tmp_path / "settings.json"
    settings = {"input_file": "данные.txt", "key_size": 256}

    write_json_file(str(path), settings)

    assert "данные.txt" in path.read_text(encoding="utf-8")
    assert read_json_file(str(path)) == settings


def test_read_json_rejects_bad_json(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{", encoding="utf-8")

    with pytest.raises(ValueError, match="Ошибка чтения JSON-файла"):
        read_json_file(str(path))


@pytest.mark.parametrize("read_file", [read_json_file, read_binary_file])
def test_read_file_requires_existing_path(tmp_path, read_file):
    with pytest.raises(FileNotFoundError, match="Файл не найден"):
        read_file(str(tmp_path / "missing"))


def test_write_binary_creates_parent_directory(tmp_path):
    path = tmp_path / "results" / "data.bin"
    data = b"\x00\xff"

    write_binary_file(str(path), data)

    assert read_binary_file(str(path)) == data

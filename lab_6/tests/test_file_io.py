import pytest

import file_io


def test_read_file_success(tmp_path):
    """Чтение существующего файла возвращает его байты."""
    path = tmp_path / "sample.bin"
    payload = b"\x00\x01\x02hello-world"
    path.write_bytes(payload)

    assert file_io.read_file(str(path)) == payload


def test_read_file_not_found(tmp_path):
    """Отсутствующий файл — FileNotFoundError с понятным сообщением."""
    missing = tmp_path / "nope.bin"
    
    with pytest.raises(FileNotFoundError, match="Файл не найден"):
        file_io.read_file(str(missing))


def test_write_file_creates_directories(tmp_path):
    """write_file создаёт вложенные директории автоматически."""
    target = tmp_path / "a" / "b" / "c" / "file.bin"
    data = b"payload-123"
    file_io.write_file(str(target), data)

    assert target.exists()
    assert target.read_bytes() == data


def test_load_settings_not_found(tmp_path):
    """Отсутствующий JSON — FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        file_io.load_settings(str(tmp_path / "missing.json"))


@pytest.mark.parametrize("bad_content", [
    "{",
    "",
    "not a json at all",
    "[1, 2",
    "{'single': 'quotes'}",
])
def test_load_settings_invalid_json(tmp_path, bad_content):
    """Параметризованная проверка разных вариантов битого JSON."""
    path = tmp_path / "bad.json"
    path.write_text(bad_content, encoding="utf-8")

    with pytest.raises(ValueError, match="Некорректный формат JSON"):
        file_io.load_settings(str(path))

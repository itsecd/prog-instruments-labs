
import json
from pathlib import Path

import pytest

from management import (
    load_settings,
    read_and_write_in_file,
    read_json_file,
)


def test_read_json_file_success(tmp_path: Path) -> None:
    """
    Проверяет успешное чтение JSON-файла.
    :param tmp_path: Временный каталог для тестовых файлов
    """
    path = tmp_path / "settings.json"
    expected = {"seed_key_length": 16}

    path.write_text(
        json.dumps(expected),
        encoding="utf-8",
    )

    data, error = read_json_file(str(path))

    assert error is None
    assert data == expected


def test_read_json_file_missing(tmp_path: Path) -> None:
    """
    Проверяет обработку отсутствующего JSON-файла.
    :param tmp_path: Временный каталог для тестовых файлов
    """
    path = tmp_path / "missing.json"

    data, error = read_json_file(str(path))

    assert data is None
    assert error == "Файл настроек не найден"


def test_read_json_file_invalid_json(tmp_path: Path) -> None:
    """
    Проверяет обработку некорректного JSON.
    :param tmp_path: Временный каталог для тестовых файлов
    """
    path = tmp_path / "bad.json"
    path.write_text(
        '{"seed_key_length": }',
        encoding="utf-8",
    )

    data, error = read_json_file(str(path))

    assert data is None
    assert error == "Некорректный формат JSON-файла"


@pytest.mark.parametrize(
    "invalid_content",
    ["{}", "[]", "null"],
)
def test_load_settings_rejects_empty_or_invalid_structure(
    tmp_path: Path,
    invalid_content: str,
) -> None:
    """
    Проверяет отклонение пустых и некорректных настроек.
    :param tmp_path: Временный каталог для тестовых файлов
    :param invalid_content: Содержимое некорректного JSON-файла
    """
    path = tmp_path / "settings.json"
    path.write_text(
        invalid_content,
        encoding="utf-8",
    )

    settings, error = load_settings(str(path))

    assert settings is None
    assert error == "Некорректные или пустые настройки"


def test_load_settings_valid(tmp_path: Path) -> None:
    """
    Проверяет успешную загрузку настроек.
    :param tmp_path: Временный каталог для тестовых файлов
    """
    path = tmp_path / "settings.json"
    expected = {
        "seed_key_length": 16,
        "rsa_key_size": 2048,
    }

    path.write_text(
        json.dumps(expected),
        encoding="utf-8",
    )

    settings, error = load_settings(str(path))

    assert settings == expected
    assert error is None


def test_read_and_write_binary_file_roundtrip(
    tmp_path: Path,
) -> None:
    """
    Проверяет запись и последующее чтение бинарных данных.
    :param tmp_path: Временный каталог для тестовых файлов
    """
    path = tmp_path / "payload.bin"
    payload = b"\x00\xffSEED-RSA\x00"

    result = read_and_write_in_file(
        str(path),
        "wb",
        payload,
    )
    restored = read_and_write_in_file(
        str(path),
        "rb",
    )

    assert result is None
    assert restored == payload


def test_read_and_write_rejects_missing_write_data(
    tmp_path: Path,
) -> None:
    """
    Проверяет ошибку записи без передачи данных.
    :param tmp_path: Временный каталог для тестовых файлов
    """
    path = tmp_path / "empty.bin"

    with pytest.raises(
        ValueError,
        match="No data provided",
    ):
        read_and_write_in_file(str(path), "wb")


def test_read_and_write_rejects_unsupported_mode(
    tmp_path: Path,
) -> None:
    """
    Проверяет обработку неподдерживаемого режима файла.
    :param tmp_path: Временный каталог для тестовых файлов
    """
    path = tmp_path / "data.bin"

    with pytest.raises(
        ValueError,
        match="Unsupported file mode",
    ):
        read_and_write_in_file(str(path), "ab")

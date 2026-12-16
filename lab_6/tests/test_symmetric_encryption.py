from pathlib import Path
from unittest.mock import Mock

import pytest

import symmetric_encryption as symmetric


@pytest.fixture
def seed_settings(
        monkeypatch: pytest.MonkeyPatch,
) -> dict[str, int]:
    """
    Подменяет чтение настроек для тестирования алгоритма SEED.
    :param monkeypatch: Фикстура для подмены функции загрузки настроек
    :return: Тестовые параметры длины ключа и размера блока
    """
    settings = {
        "seed_key_length": 16,
        "seed_block_size": 16,
    }
    settings_stub = Mock(return_value=(settings, None))
    monkeypatch.setattr(symmetric, "load_settings", settings_stub)

    return settings


def test_generate_seed_key_has_configured_length(
        seed_settings: dict[str, int],
) -> None:
    """
    Проверяет длину сгенерированного симметричного ключа.
    :param seed_settings: Тестовые настройки алгоритма SEED
    """
    key = symmetric.generate_seed_key()

    assert isinstance(key, bytes)
    assert len(key) == seed_settings["seed_key_length"]


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        (None, "Файл настроек не найден"),
        ({}, "Некорректные настройки"),
    ],
)
def test_generate_seed_key_invalid_settings(
        monkeypatch: pytest.MonkeyPatch,
        settings: dict[str, int] | None,
        error: str,
) -> None:
    """
    Проверяет отказ от генерации ключа при ошибке настроек.
    :param monkeypatch: Фикстура для подмены загрузки настроек
    :param settings: Некорректный набор настроек
    :param error: Сообщение об ошибке загрузки настроек
    """
    settings_stub = Mock(return_value=(settings, error))
    monkeypatch.setattr(symmetric, "load_settings", settings_stub)

    with pytest.raises(ValueError, match="Invalid application settings"):
        symmetric.generate_seed_key()


@pytest.mark.parametrize(
    "plaintext",
    [
        pytest.param(b"", id="empty"),
        pytest.param(b"hello", id="short"),
        pytest.param(b"0123456789abcdef", id="one-block"),
        pytest.param(bytes(range(256)) * 40, id="large"),
    ],
)
def test_seed_encrypt_decrypt_roundtrip(
        tmp_path: Path,
        seed_settings: dict[str, int],
        plaintext: bytes,
) -> None:
    """
    Проверяет восстановление данных после шифрования и расшифрования.
    :param tmp_path: Временный каталог для тестовых файлов
    :param seed_settings: Подменённые параметры алгоритма SEED
    :param plaintext: Исходное содержимое тестового файла
    """
    original = tmp_path / "original.bin"
    encrypted = tmp_path / "encrypted.bin"
    recovered = tmp_path / "recovered.bin"
    key = b"k" * seed_settings["seed_key_length"]
    original.write_bytes(plaintext)

    encryption_result = symmetric.encrypt_file_seed(
        str(original),
        str(encrypted),
        key,
    )
    decryption_result = symmetric.decrypt_file_seed(
        str(encrypted),
        str(recovered),
        key,
    )

    assert encryption_result is True
    assert encrypted.exists()
    assert encrypted.read_bytes() != plaintext
    assert decryption_result is True
    assert recovered.read_bytes() == plaintext


def test_seed_encrypt_rejects_missing_input(
        tmp_path: Path,
        seed_settings: dict[str, int],
) -> None:
    """
    Проверяет отказ от шифрования при отсутствии исходного файла.
    :param tmp_path: Временный каталог для тестовых файлов
    :param seed_settings: Подменённые параметры алгоритма SEED
    """
    missing = tmp_path / "missing.bin"
    encrypted = tmp_path / "encrypted.bin"
    key = b"k" * seed_settings["seed_key_length"]

    result = symmetric.encrypt_file_seed(
        str(missing),
        str(encrypted),
        key,
    )

    assert result is False
    assert not encrypted.exists()


def test_seed_decrypt_rejects_short_iv(
        tmp_path: Path,
        seed_settings: dict[str, int],
) -> None:
    """
    Проверяет отказ от расшифрования при коротком векторе IV.
    :param tmp_path: Временный каталог для тестовых файлов
    :param seed_settings: Подменённые параметры алгоритма SEED
    """
    encrypted = tmp_path / "encrypted.bin"
    recovered = tmp_path / "recovered.bin"
    key = b"k" * seed_settings["seed_key_length"]
    encrypted.write_bytes(b"short IV")

    result = symmetric.decrypt_file_seed(
        str(encrypted),
        str(recovered),
        key,
    )

    assert result is False
    assert not recovered.exists()


def test_seed_decrypt_rejects_damaged_ciphertext(
        tmp_path: Path,
        seed_settings: dict[str, int],
) -> None:
    """
    Проверяет отказ от расшифрования повреждённых данных.
    :param tmp_path: Временный каталог для тестовых файлов
    :param seed_settings: Подменённые параметры алгоритма SEED
    """
    original = tmp_path / "original.bin"
    encrypted = tmp_path / "encrypted.bin"
    recovered = tmp_path / "recovered.bin"
    key = b"k" * seed_settings["seed_key_length"]
    original.write_bytes(b"Secret test data")

    assert symmetric.encrypt_file_seed(
        str(original),
        str(encrypted),
        key,
    ) is True

    encrypted.write_bytes(encrypted.read_bytes()[:-1])

    result = symmetric.decrypt_file_seed(
        str(encrypted),
        str(recovered),
        key,
    )

    assert result is False
    assert not recovered.exists()


def test_save_and_load_bytes(tmp_path: Path) -> None:
    """
    Проверяет сохранение и загрузку бинарных данных.
    :param tmp_path: Временный каталог для тестовых файлов
    """
    path = tmp_path / "symmetric-key.bin"
    payload = b"\x00\x01encrypted-key\xff"

    assert symmetric.save_bytes_to_file(payload, str(path)) is True
    assert symmetric.load_bytes_from_file(str(path)) == payload


def test_load_bytes_missing_file(tmp_path: Path) -> None:
    """
    Проверяет загрузку данных из отсутствующего файла.
    :param tmp_path: Временный каталог для тестовых файлов
    """
    missing = tmp_path / "missing.bin"

    assert symmetric.load_bytes_from_file(str(missing)) is None


def test_save_bytes_to_nonexistent_directory(tmp_path: Path) -> None:
    """
    Проверяет ошибку записи данных в отсутствующий каталог.
    :param tmp_path: Временный каталог для тестовых файлов
    """
    destination = tmp_path / "missing" / "file.bin"

    assert symmetric.save_bytes_to_file(
        b"secret",
        str(destination),
    ) is False

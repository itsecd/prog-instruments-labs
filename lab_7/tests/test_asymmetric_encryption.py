from pathlib import Path
from unittest.mock import Mock

import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

import asymmetric_encryption as asymmetric


@pytest.fixture(scope="module")
def rsa_key_pair() -> tuple[rsa.RSAPrivateKey, rsa.RSAPublicKey]:
    """
    Создаёт пару ключей RSA для независимых проверок криптографии
    :return: Закрытый и соответствующий ему открытый ключи RSA
    """
    private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )

    return private_key, private_key.public_key()


def test_generate_rsa_keys_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Проверяет генерацию RSA-ключей по настройкам приложения
    :param monkeypatch: Фикстура для подмены загрузки настроек
    """
    settings_stub = Mock(return_value=({"rsa_key_size": 2048}, None))
    monkeypatch.setattr(asymmetric, "load_settings", settings_stub)

    private_key, public_key = asymmetric.generate_rsa_keys(
        "test_settings.json"
    )

    assert private_key.key_size == 2048
    assert public_key.public_numbers() == (
        private_key.public_key().public_numbers()
    )
    settings_stub.assert_called_once_with("test_settings.json")


@pytest.mark.parametrize(
    "error_text",
    ["Файл настроек не найден", "Некорректный формат JSON-файла"],
)
def test_generate_rsa_keys_invalid_settings(
    monkeypatch: pytest.MonkeyPatch,
    error_text: str,
) -> None:
    """
    Проверяет отказ от генерации RSA при ошибке настроек
    :param monkeypatch: Фикстура для подмены загрузки настроек
    :param error_text: Сообщение об ошибке чтения настроек
    """
    settings_stub = Mock(return_value=(None, error_text))
    monkeypatch.setattr(asymmetric, "load_settings", settings_stub)

    with pytest.raises(ValueError, match="Invalid application settings"):
        asymmetric.generate_rsa_keys()

    settings_stub.assert_called_once_with("settings.json")


def test_private_key_pem_roundtrip(
    tmp_path: Path,
    rsa_key_pair: tuple[rsa.RSAPrivateKey, rsa.RSAPublicKey],
) -> None:
    """
    Проверяет сохранение и восстановление закрытого ключа PEM
    :param tmp_path: Временный каталог для тестовых файлов
    :param rsa_key_pair: Тестовая пара ключей RSA
    """
    private_key, _ = rsa_key_pair
    path = tmp_path / "private.pem"

    assert asymmetric.serialize_rsa_private_key(
        private_key, str(path)
    ) is True
    assert path.read_bytes().startswith(b"-----BEGIN RSA PRIVATE KEY-----")

    restored = asymmetric.deserialize_rsa_private_key(str(path))

    assert restored is not None
    assert restored.private_numbers() == private_key.private_numbers()


def test_public_key_pem_roundtrip(
    tmp_path: Path,
    rsa_key_pair: tuple[rsa.RSAPrivateKey, rsa.RSAPublicKey],
) -> None:
    """
    Проверяет сохранение и восстановление открытого ключа PEM.
    :param tmp_path: Временный каталог для тестовых файлов
    :param rsa_key_pair: Тестовая пара ключей RSA
    """
    _, public_key = rsa_key_pair
    path = tmp_path / "public.pem"

    assert asymmetric.serialize_rsa_public_key(
        public_key, str(path)
    ) is True
    assert path.read_bytes().startswith(b"-----BEGIN PUBLIC KEY-----")

    restored = asymmetric.deserialize_rsa_public_key(str(path))

    assert restored is not None
    assert restored.public_numbers() == public_key.public_numbers()


@pytest.mark.parametrize(
    "symmetric_key",
    [
        pytest.param(b"\x00" * 16, id="zero-bytes"),
        pytest.param(bytes(range(16)), id="mixed-bytes"),
        pytest.param(b"\xff" * 32, id="longer-key"),
    ],
)
def test_rsa_encrypt_decrypt_roundtrip(
    rsa_key_pair: tuple[rsa.RSAPrivateKey, rsa.RSAPublicKey],
    symmetric_key: bytes,
) -> None:
    """
    Проверяет восстановление симметричного ключа через RSA-OAEP
    :param rsa_key_pair: Тестовая пара ключей RSA
    :param symmetric_key: Тестовый симметричный ключ
    """
    private_key, public_key = rsa_key_pair

    encrypted = asymmetric.encrypt_symmetric_key_rsa(
        symmetric_key, public_key
    )

    assert isinstance(encrypted, bytes)
    assert encrypted != symmetric_key
    assert len(encrypted) == private_key.key_size // 8
    assert asymmetric.decrypt_symmetric_key_rsa(
        encrypted, private_key
    ) == symmetric_key


def test_rsa_decrypt_rejects_invalid_ciphertext(
    rsa_key_pair: tuple[rsa.RSAPrivateKey, rsa.RSAPublicKey],
) -> None:
    """
    Проверяет обработку некорректных зашифрованных данных
    :param rsa_key_pair: Тестовая пара ключей RSA
    """
    private_key, _ = rsa_key_pair

    assert asymmetric.decrypt_symmetric_key_rsa(
        b"not-a-valid-rsa-message", private_key
    ) is None


def test_rsa_decrypt_rejects_wrong_private_key(
    rsa_key_pair: tuple[rsa.RSAPrivateKey, rsa.RSAPublicKey],
) -> None:
    """
    Проверяет отказ от расшифрования с чужим закрытым ключом
    :param rsa_key_pair: Тестовая пара ключей RSA
    """
    _, public_key = rsa_key_pair
    wrong_private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )
    encrypted = asymmetric.encrypt_symmetric_key_rsa(
        b"1234567890abcdef", public_key
    )

    assert encrypted is not None
    assert asymmetric.decrypt_symmetric_key_rsa(
        encrypted, wrong_private_key
    ) is None


def test_rsa_encrypt_rejects_oversized_message(
    rsa_key_pair: tuple[rsa.RSAPrivateKey, rsa.RSAPublicKey],
) -> None:
    """
    Проверяет отказ RSA-OAEP от шифрования слишком длинных данных
    :param rsa_key_pair: Тестовая пара ключей RSA
    """
    _, public_key = rsa_key_pair

    assert asymmetric.encrypt_symmetric_key_rsa(
        b"A" * 500, public_key
    ) is None


@pytest.mark.parametrize("key_type", ["private", "public"])
def test_rsa_deserialization_missing_file(
    tmp_path: Path,
    key_type: str,
) -> None:
    """
    Проверяет чтение отсутствующего файла закрытого или открытого ключа.
    :param tmp_path: Временный каталог для тестовых файлов
    :param key_type: Тип загружаемого ключа RSA
    """
    path = tmp_path / "missing.pem"

    if key_type == "private":
        result = asymmetric.deserialize_rsa_private_key(str(path))
    else:
        result = asymmetric.deserialize_rsa_public_key(str(path))

    assert result is None


@pytest.mark.parametrize("key_type", ["private", "public"])
def test_rsa_deserialization_invalid_pem(
    tmp_path: Path,
    key_type: str,
) -> None:
    """
    Проверяет обработку повреждённого PEM-файла ключа RSA
    :param tmp_path: Временный каталог для тестовых файлов
    :param key_type: Тип загружаемого ключа RSA
    """
    path = tmp_path / "damaged.pem"
    path.write_text("Not a PEM key", encoding="utf-8")

    if key_type == "private":
        result = asymmetric.deserialize_rsa_private_key(str(path))
    else:
        result = asymmetric.deserialize_rsa_public_key(str(path))

    assert result is None


@pytest.mark.parametrize("key_type", ["private", "public"])
def test_rsa_serialization_missing_directory(
    tmp_path: Path,
    rsa_key_pair: tuple[rsa.RSAPrivateKey, rsa.RSAPublicKey],
    key_type: str,
) -> None:
    """
    Проверяет отказ от сохранения ключа в несуществующий каталог
    :param tmp_path: Временный каталог для тестовых файлов
    :param rsa_key_pair: Тестовая пара ключей RSA
    :param key_type: Тип сохраняемого ключа RSA
    """
    private_key, public_key = rsa_key_pair
    path = tmp_path / "missing-directory" / "key.pem"

    if key_type == "private":
        result = asymmetric.serialize_rsa_private_key(
            private_key, str(path)
        )
    else:
        result = asymmetric.serialize_rsa_public_key(
            public_key, str(path)
        )

    assert result is False
    assert not path.exists()


@pytest.mark.parametrize("key_type", ["private", "public"])
def test_rsa_serialization_handles_write_error(
    monkeypatch: pytest.MonkeyPatch,
    rsa_key_pair: tuple[rsa.RSAPrivateKey, rsa.RSAPublicKey],
    key_type: str,
) -> None:
    """
    Проверяет реакцию сериализации RSA на ошибку записи файла
    :param monkeypatch: Фикстура для подмены записи PEM-файла
    :param rsa_key_pair: Тестовая пара ключей RSA
    :param key_type: Тип сохраняемого ключа RSA
    """
    private_key, public_key = rsa_key_pair
    write_stub = Mock(side_effect=OSError("Disk write failed"))
    monkeypatch.setattr(asymmetric, "write_in_file_pem", write_stub)

    if key_type == "private":
        result = asymmetric.serialize_rsa_private_key(
            private_key, "key.pem"
        )
    else:
        result = asymmetric.serialize_rsa_public_key(
            public_key, "key.pem"
        )

    assert result is False
    write_stub.assert_called_once()
    assert write_stub.call_args.args[0] == "key.pem"
    assert write_stub.call_args.args[1].startswith(b"-----BEGIN ")

import json

import pytest

import main as app
import keys_generation

from incription import (
    encrypt_file_3des,
    session_key_decryption,
)
from decription import decrypt_file_3des


# 1. Проверка успешной загрузки конфигурации
def test_load_config_success(tmp_path):
    config = {
        "symmetric_key": "session_key/session_key.pem",
        "users": {
            "Alice": {
                "public_key": "public_keys/public_key_Alice.pem",
                "private_key": "private_keys/private_key_Alice.pem",
            }
        },
    }

    config_path = tmp_path / "settings.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    result = keys_generation.load_config(str(config_path))

    assert result == config


# 2. Проверка обработки отсутствующего файла конфигурации
def test_load_config_file_not_found(tmp_path, capsys):
    config_path = tmp_path / "missing.json"

    result = keys_generation.load_config(str(config_path))

    assert result == {}
    assert "Error: settings.json not found" in capsys.readouterr().out


# 4. Проверка генерации и сохранения симметричного ключа
def test_triple_des_key_generation(tmp_path, monkeypatch):
    key_path = tmp_path / "session_key" / "session_key.pem"

    # Подменяем генератор случайных чисел для предсказуемого результата.
    monkeypatch.setattr(
        keys_generation.os,
        "urandom",
        lambda size: b"K" * size,
    )

    config = {"symmetric_key": str(key_path)}

    keys_generation.triple_des_key_generation(24, config)

    assert key_path.exists()
    assert key_path.read_bytes() == b"K" * 24


# 5. Проверка обработки неизвестного пользователя при генерации RSA-ключей
def test_rsa_key_generation_unknown_user():
    config = {"users": {}}

    with pytest.raises(ValueError, match="User Unknown not found"):
        keys_generation.rsa_key_generation(config, "Unknown")


# 6. Проверка полного цикла шифрования и расшифровки сессионного ключа
def test_rsa_session_key_roundtrip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    private_dir = tmp_path / "private_keys"
    public_dir = tmp_path / "public_keys"
    session_dir = tmp_path / "session_key"

    private_dir.mkdir()
    public_dir.mkdir()
    session_dir.mkdir()

    session_key_path = session_dir / "session_key.pem"

    config = {
        "symmetric_key": str(session_key_path),
        "users": {
            "Alice": {
                "private_key": str(private_dir / "private_key_Alice.pem"),
                "public_key": str(public_dir / "public_key_Alice.pem"),
            }
        },
    }

    original_key = b"0123456789abcdef01234567"
    session_key_path.write_bytes(original_key)

    # Генерируем пару RSA-ключей.
    keys_generation.rsa_key_generation(config, "Alice")

    # Шифруем сессионный ключ открытым RSA-ключом.
    keys_generation.encrypt_session_key_for_user(config, "Alice")

    # Расшифровываем сессионный ключ закрытым RSA-ключом.
    decrypted_key = session_key_decryption(config, "Alice")

    assert decrypted_key == original_key


# 7. Проверка полного цикла шифрования и расшифровки файла через 3DES
def test_file_encryption_decryption_roundtrip(tmp_path):
    input_file = tmp_path / "input.txt"
    encrypted_file = tmp_path / "encrypted.bin"
    decrypted_file = tmp_path / "decrypted.txt"

    original_data = b"Test data for 3DES encryption."
    session_key = b"0123456789abcdef01234567"

    input_file.write_bytes(original_data)

    encrypt_file_3des(
        str(input_file),
        str(encrypted_file),
        session_key,
    )

    assert encrypted_file.exists()
    assert encrypted_file.read_bytes() != original_data

    decrypt_file_3des(
        str(encrypted_file),
        str(decrypted_file),
        session_key,
    )

    assert decrypted_file.exists()
    assert decrypted_file.read_bytes() == original_data


# 8. Проверка завершения main при отсутствии конфигурации
def test_main_stops_without_config(monkeypatch):
    monkeypatch.setattr(app, "load_config", lambda _: {})

    def unexpected_input(_):
        pytest.fail("Программа не должна запрашивать ввод без конфигурации")

    monkeypatch.setattr("builtins.input", unexpected_input)

    app.main()


# 9. Проверка корректного завершения программы через главное меню
def test_main_exit(monkeypatch, capsys):
    config = {"files": {}, "users": {}}

    monkeypatch.setattr(app, "load_config", lambda _: config)
    monkeypatch.setattr("builtins.input", lambda _: "0")

    app.main()

    output = capsys.readouterr().out

    assert "Hybrid cryptosystem" in output
    assert "Exit..." in output


# 10. Проверка сценария шифрования файла через главное меню
def test_main_encryption_scenario(monkeypatch):
    config = {
        "files": {
            "initial": "text.txt",
            "incrypted": "encrypted.txt",
            "decrypted": "decrypted.txt",
        },
        "users": {},
    }

    monkeypatch.setattr(app, "load_config", lambda _: config)

    # Подготавливаем последовательность пользовательского ввода.
    inputs = iter(["2", "Alice", "0"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    calls = {
        "session_key_decryption": [],
        "encrypt_file_3des": [],
    }

    # Заглушка для расшифровки сессионного ключа.
    def fake_session_key_decryption(config_arg, username):
        calls["session_key_decryption"].append(
            (config_arg, username)
        )
        return b"test_session_key"

    # Заглушка для шифрования файла.
    def fake_encrypt_file_3des(input_path, output_path, key):
        calls["encrypt_file_3des"].append(
            (input_path, output_path, key)
        )

    monkeypatch.setattr(
        app,
        "session_key_decryption",
        fake_session_key_decryption,
    )
    monkeypatch.setattr(
        app,
        "encrypt_file_3des",
        fake_encrypt_file_3des,
    )

    app.main()

    assert calls["session_key_decryption"] == [
        (config, "Alice")
    ]

    assert calls["encrypt_file_3des"] == [
        ("text.txt", "encrypted.txt", b"test_session_key")
    ]
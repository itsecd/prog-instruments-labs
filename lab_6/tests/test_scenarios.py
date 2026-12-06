from unittest.mock import MagicMock, patch

import pytest

import scenarios


def test_generate_keys_calls_all_steps():
    """
    Мок-тест: проверяем, что generate_keys выполняет все шаги
    в правильном порядке с правильными аргументами.
    """
    with patch("scenarios.symmetric.generate_random_bytes") as mock_rand, \
         patch("scenarios.rsa_keys.generate_rsa_keys") as mock_gen, \
         patch("scenarios.rsa_keys.save_rsa_keys") as mock_save, \
         patch("scenarios.rsa_keys.rsa_encrypt") as mock_enc, \
         patch("scenarios.file_io.write_file") as mock_write:

        mock_rand.side_effect = [b"K" * 32, b"N" * 16]
        mock_gen.return_value = (MagicMock(), MagicMock())
        mock_enc.return_value = b"encrypted_sym"

        scenarios.generate_keys(
            nonce_path="n.bin",
            encrypted_sym_key_path="s.bin",
            public_key_path="pub.pem",
            private_key_path="priv.pem",
            key_size=32,
            nonce_size=16,
        )

        # 1. Сгенерированы симметричный ключ и nonce
        mock_rand.assert_any_call(32)
        mock_rand.assert_any_call(16)
        # 2. Сгенерирована RSA-пара
        mock_gen.assert_called_once_with(key_size=2048)
        # 3. Ключи сохранены
        mock_save.assert_called_once()
        # 4. Симметричный ключ зашифрован публичным
        mock_enc.assert_called_once_with(mock_gen.return_value[1], b"K" * 32)
        # 5. Записаны зашифрованный симметричный ключ и nonce
        assert mock_write.call_count == 2
        mock_write.assert_any_call("s.bin", b"encrypted_sym")
        mock_write.assert_any_call("n.bin", b"N" * 16)


def test_encrypt_data_with_mocked_context():
    """
    Мок-тест: проверяем поток вызовов при шифровании
    """
    with patch("scenarios._load_crypto_context") as mock_ctx, \
         patch("scenarios.file_io.read_file") as mock_read, \
         patch("scenarios.symmetric.chacha20_crypt") as mock_crypt, \
         patch("scenarios.file_io.write_file") as mock_write:

        mock_ctx.return_value = (b"key" * 8, b"N" * 16)
        mock_read.return_value = b"plaintext-bytes"
        mock_crypt.return_value = b"ciphertext-bytes"

        scenarios.encrypt_data(
            input_file="in.txt",
            private_key_path="priv.pem",
            encrypted_sym_key_path="sym.bin",
            nonce_path="nonce.bin",
            output_file="out.bin",
            nonce_size=16,
        )

        mock_ctx.assert_called_once_with("priv.pem", "sym.bin", "nonce.bin", 16)
        mock_read.assert_called_once_with("in.txt")
        mock_crypt.assert_called_once_with(b"plaintext-bytes", b"key" * 8, b"N" * 16)
        mock_write.assert_called_once_with("out.bin", b"ciphertext-bytes")


def test_encrypt_data_propagates_file_not_found():
    """Ошибка FileNotFoundError на этапе контекста пробрасывается наружу."""
    with patch("scenarios._load_crypto_context",
               side_effect=FileNotFoundError("missing")):
        with pytest.raises(FileNotFoundError, match="файл не найден"):
            scenarios.encrypt_data(
                input_file="in.txt",
                private_key_path="priv.pem",
                encrypted_sym_key_path="sym.bin",
                nonce_path="nonce.bin",
                output_file="out.bin",
                nonce_size=16,
            )


def test_full_hybrid_roundtrip(tmp_path):
    """
    Интеграционный тест: генерация ключей - шифрование - дешифрование
    """
    nonce_path = str(tmp_path / "nonce.bin")
    sym_key_path = str(tmp_path / "sym.bin")
    pub_path = str(tmp_path / "pub.pem")
    priv_path = str(tmp_path / "priv.pem")

    scenarios.generate_keys(
        nonce_path=nonce_path,
        encrypted_sym_key_path=sym_key_path,
        public_key_path=pub_path,
        private_key_path=priv_path,
        key_size=32,
        nonce_size=16,
    )

    initial = tmp_path / "initial.txt"
    encrypted = tmp_path / "encrypted.bin"
    decrypted = tmp_path / "decrypted.txt"

    original = b"test data for full roundtrip" * 10
    initial.write_bytes(original)

    scenarios.encrypt_data(
        input_file=str(initial),
        private_key_path=priv_path,
        encrypted_sym_key_path=sym_key_path,
        nonce_path=nonce_path,
        output_file=str(encrypted),
        nonce_size=16,
    )

    assert encrypted.exists()
    assert encrypted.read_bytes() != original

    scenarios.decrypt_data(
        input_file=str(encrypted),
        private_key_path=priv_path,
        encrypted_sym_key_path=sym_key_path,
        nonce_path=nonce_path,
        output_file=str(decrypted),
        nonce_size=16,
    )

    assert decrypted.read_bytes() == original
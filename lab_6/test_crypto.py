import pytest
from asymmetric_crypto import (
    decrypt_symmetric_key,
    encrypt_symmetric_key,
    generate_rsa_key,
    load_private_key,
    save_private_key,
    save_public_key,
)
from cryptography.hazmat.primitives.serialization import load_pem_public_key
from symmetric_crypto import (
    decrypt_file_camellia,
    encrypt_file_camellia,
    generate_symmetric_key,
)


@pytest.mark.parametrize("size", [128, 192, 256])
def test_camellia_key_has_requested_size(size):
    assert len(generate_symmetric_key(size)) == size // 8


@pytest.mark.parametrize("invalid_size", [0, 64, 129])
def test_camellia_rejects_unsupported_key_size(invalid_size):
    with pytest.raises(ValueError, match="Длина ключа Camellia"):
        generate_symmetric_key(invalid_size)


@pytest.mark.parametrize("payload", [b"", b"x" * 16, bytes(range(256))])
def test_camellia_round_trip(tmp_path, payload):
    source = tmp_path / "input.bin"
    encrypted = tmp_path / "encrypted.bin"
    restored = tmp_path / "restored.bin"
    source.write_bytes(payload)
    key = generate_symmetric_key(256)

    encrypt_file_camellia(str(source), str(encrypted), key)
    decrypt_file_camellia(str(encrypted), str(restored), key)

    assert encrypted.read_bytes() != payload
    assert restored.read_bytes() == payload


def test_camellia_rejects_truncated_file(tmp_path):
    encrypted = tmp_path / "broken.bin"
    restored = tmp_path / "restored.bin"
    encrypted.write_bytes(b"short IV")

    with pytest.raises(ValueError):
        decrypt_file_camellia(str(encrypted), str(restored), b"x" * 32)

    assert not restored.exists()


def test_saved_rsa_keys_can_wrap_and_unwrap_camellia_key(tmp_path):
    private_path = tmp_path / "keys" / "private.pem"
    public_path = tmp_path / "keys" / "public.pem"
    private_key, public_key = generate_rsa_key()
    save_private_key(private_key, str(private_path))
    save_public_key(public_key, str(public_path))
    saved_private_key = load_private_key(str(private_path))
    saved_public_key = load_pem_public_key(public_path.read_bytes())
    camellia_key = generate_symmetric_key(256)

    wrapped_key = encrypt_symmetric_key(camellia_key, saved_public_key)

    assert len(wrapped_key) == 256
    assert decrypt_symmetric_key(wrapped_key, saved_private_key) == camellia_key


def test_load_private_key_rejects_bad_pem(tmp_path):
    bad_key = tmp_path / "bad.pem"
    bad_key.write_bytes(b"invalid PEM")

    with pytest.raises(ValueError, match="Не удалось прочитать закрытый RSA-ключ"):
        load_private_key(str(bad_key))

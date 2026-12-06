import pytest

import symmetric


@pytest.mark.parametrize("size", [1, 16, 32, 64, 128])
def test_generate_random_bytes_size(size):
    data = symmetric.generate_random_bytes(size)

    assert isinstance(data, bytes)
    assert len(data) == size


@pytest.mark.parametrize("size", [0, -1, -100])
def test_generate_random_bytes_invalid_size(size):
    """Неположительный размер — ValueError."""
    with pytest.raises(ValueError, match="Размер должен быть положительным"):
        symmetric.generate_random_bytes(size)


def test_load_nonce_success(tmp_path):
    """Корректный nonce нужного размера загружается без ошибок."""
    nonce = b"x" * 16
    path = tmp_path / "nonce.bin"
    path.write_bytes(nonce)

    assert symmetric.load_nonce(str(path), 16) == nonce


def test_load_nonce_wrong_size(tmp_path):
    """Неверный размер nonce — ValueError с указанием размеров."""
    path = tmp_path / "nonce.bin"
    path.write_bytes(b"short")

    with pytest.raises(ValueError, match="Nonce должен быть 16 байт"):
        symmetric.load_nonce(str(path), 16)


@pytest.mark.parametrize("payload", [
    b"a",
    b"hello world",
    b"\x00" * 100,
    b"\xff" * 1000,
    bytes(range(256)) * 4,
])
def test_chacha20_roundtrip(payload):
    key = symmetric.generate_random_bytes(32)
    nonce = symmetric.generate_random_bytes(16)

    encrypted = symmetric.chacha20_crypt(payload, key, nonce)
    assert encrypted != payload
    assert symmetric.chacha20_crypt(encrypted, key, nonce) == payload
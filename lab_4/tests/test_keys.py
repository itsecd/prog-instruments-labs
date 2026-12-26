from unittest.mock import patch

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, rsa

import key_utils
import scenario1
import scenario2
import scenario3
from file_io import read_bytes


@pytest.fixture(scope="module")
def keys():
    return scenario1.generate_asymmetric_keys()


@pytest.mark.parametrize("bits, length", [(128, 16), (192, 24), (256, 32)])
def test_aes_size(bits, length):
    key = scenario1.generate_symmetric_key(bits)
    assert isinstance(key, bytes)
    assert len(key) == length


@pytest.mark.parametrize("bits", [-1, 0, 16, 129, 512])
def test_invalid_size(bits):
    with pytest.raises(ValueError, match="Key size"):
        scenario1.generate_symmetric_key(bits)


def test_empty_path(tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        scenario1.run_scenario1(
            str(tmp_path / "key"), "", str(tmp_path / "private"), 128
        )
    assert error.value.filename == ""
    assert not list(tmp_path.iterdir())


def test_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        scenario1.run_scenario1(
            str(tmp_path / "key"),
            str(tmp_path / "missing" / "out"),
            str(tmp_path / "priv"),
            128,
        )
    assert not list(tmp_path.iterdir())


def test_rsa_pair(keys):
    private, public = keys
    assert public.key_size == 2048
    assert private.public_key().public_numbers() == public.public_numbers()


def test_pem_files(keys, tmp_path):
    private, public = keys
    pub, prv = tmp_path / "public.pem", tmp_path / "private.pem"
    with patch("scenario1.generate_asymmetric_keys", return_value=keys):
        scenario1.run_scenario1(str(tmp_path / "key"), str(pub), str(prv), 128)
    assert (pub.read_bytes(), prv.read_bytes()) == scenario1.serialize_keys(
        public, private
    )
    assert serialization.load_pem_public_key(pub.read_bytes()) == public
    loaded = serialization.load_pem_private_key(prv.read_bytes(), password=None)
    assert isinstance(loaded, rsa.RSAPrivateKey)
    assert loaded.private_numbers() == private.private_numbers()


def test_wrapped_key(keys, tmp_path):
    private, public = keys
    path = tmp_path / "key.bin"
    key = bytes(range(32))
    wrapped = scenario1.encrypt_symmetric_key(key, public)
    with (
        patch("scenario1.generate_asymmetric_keys", return_value=keys),
        patch("scenario1.generate_symmetric_key", return_value=key),
        patch("scenario1.encrypt_symmetric_key", return_value=wrapped) as encrypt,
    ):
        scenario1.run_scenario1(
            str(path), str(tmp_path / "pub"), str(tmp_path / "priv"), 256
        )
    encrypt.assert_called_once_with(key, public)
    assert path.read_bytes() == wrapped
    assert key_utils.decrypt_symmetric_key(wrapped, private) == key


@pytest.mark.parametrize("module", [scenario2, scenario3])
def test_non_rsa_key(module, tmp_path):
    path = tmp_path / "other.pem"
    key = ed25519.Ed25519PrivateKey.generate()
    path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    with pytest.raises(ValueError, match="Expected RSA"):
        key_utils.load_private_key(str(path))
    with pytest.raises(ValueError, match="Expected RSA"):
        if module is scenario2:
            scenario2.run_scenario2("input", str(path), "key", "out")
        else:
            scenario3.run_scenario3(str(path), str(path), "key", "out")


def test_missing_key(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_bytes(str(tmp_path / "missing.bin"))


def test_write_denied():
    with patch("file_io.open", side_effect=PermissionError, create=True) as mocked:
        with pytest.raises(PermissionError):
            scenario1.run_scenario1("key.bin", "pub.pem", "priv.pem", 128)
        mocked.assert_called_once_with("pub.pem", "wb")

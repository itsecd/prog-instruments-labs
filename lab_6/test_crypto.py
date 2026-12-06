import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey, RSAPublicKey

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import asymmetric  # noqa: E402
import generate_key  # noqa: E402
import load_and_save_data  # noqa: E402
import main  # noqa: E402
import symmetric  # noqa: E402


@pytest.fixture(scope="module")
def rsa_pair() -> tuple[RSAPrivateKey, RSAPublicKey]:
    return generate_key.generating_asymmetric_key()


@pytest.mark.parametrize("size", [5, 8, 16])
def test_generating_symmetric_key_length(size: int) -> None:
    key = generate_key.generating_symmetric_key(size)
    assert isinstance(key, bytes)
    assert len(key) == size


def test_generating_symmetric_key_randomness() -> None:
    key_1 = generate_key.generating_symmetric_key(16)
    key_2 = generate_key.generating_symmetric_key(16)
    assert key_1 != key_2


def test_generating_asymmetric_key_pair(rsa_pair: tuple[RSAPrivateKey, RSAPublicKey]) -> None:
    private_key, public_key = rsa_pair
    assert isinstance(private_key, RSAPrivateKey)
    assert isinstance(public_key, RSAPublicKey)
    assert private_key.key_size == 2048


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Hello, CAST5!",
        "Привет, гибридная криптосистема!",
        "Long payload: " + "x" * 500,
    ],
)
def test_symmetric_encrypt_decrypt_roundtrip(text: str) -> None:
    key = generate_key.generating_symmetric_key(16)
    encrypted = symmetric.encrypt_text(text, key)
    assert len(encrypted) >= 16
    assert symmetric.decrypt_text(encrypted, key) == text


def test_symmetric_encrypt_uses_random_iv() -> None:
    key = generate_key.generating_symmetric_key(16)
    encrypted_1 = symmetric.encrypt_text("same text", key)
    encrypted_2 = symmetric.encrypt_text("same text", key)
    assert encrypted_1[:8] != encrypted_2[:8]
    assert encrypted_1 != encrypted_2


def test_symmetric_decrypt_invalid_key_raises() -> None:
    key_1 = generate_key.generating_symmetric_key(16)
    key_2 = generate_key.generating_symmetric_key(16)
    encrypted = symmetric.encrypt_text("secret message", key_1)
    with pytest.raises((ValueError, UnicodeDecodeError)):
        symmetric.decrypt_text(encrypted, key_2)


def test_asymmetric_encrypt_decrypt_roundtrip(
    rsa_pair: tuple[RSAPrivateKey, RSAPublicKey],
) -> None:
    private_key, public_key = rsa_pair
    sym_key = generate_key.generating_symmetric_key(16)
    encrypted_key = asymmetric.encrypt_symmetric_key(sym_key, public_key)
    assert encrypted_key != sym_key
    assert asymmetric.decrypt_key(encrypted_key, private_key) == sym_key


def test_asymmetric_decrypt_wrong_private_key_raises(
    rsa_pair: tuple[RSAPrivateKey, RSAPublicKey],
) -> None:
    _, public_key = rsa_pair
    other_private_key, _ = generate_key.generating_asymmetric_key()
    sym_key = generate_key.generating_symmetric_key(16)
    encrypted_key = asymmetric.encrypt_symmetric_key(sym_key, public_key)
    with pytest.raises(ValueError):
        asymmetric.decrypt_key(encrypted_key, other_private_key)


def test_load_and_save_keys_and_files(
    tmp_path: Path,
    rsa_pair: tuple[RSAPrivateKey, RSAPublicKey],
) -> None:
    private_key, public_key = rsa_pair
    priv_path = str(tmp_path / "private.pem")
    pub_path = str(tmp_path / "public.pem")
    sym_path = str(tmp_path / "sym.enc")
    text_path = str(tmp_path / "plain.txt")
    bin_path = str(tmp_path / "data.bin")
    json_path = str(tmp_path / "settings.json")

    load_and_save_data.save_asym_keys(private_key, public_key, priv_path, pub_path)
    loaded_priv = load_and_save_data.load_private_key(priv_path)
    loaded_pub = load_and_save_data.load_public_key(pub_path)
    assert loaded_priv is not None
    assert loaded_pub is not None

    load_and_save_data.save_symmetric_key(b"enc-key-bytes", sym_path)
    assert load_and_save_data.load_encrypt_symmetric_key(sym_path) == b"enc-key-bytes"

    load_and_save_data.write_text_file("Тестовый текст", text_path)
    assert load_and_save_data.read_text_file(text_path) == "Тестовый текст"

    load_and_save_data.write_binary_file(b"\x00\x01\x02", bin_path)
    assert load_and_save_data.read_binary_file(bin_path) == b"\x00\x01\x02"

    Path(json_path).write_text(json.dumps({"key_len": 64}), encoding="utf-8")
    assert load_and_save_data.load_json(json_path) == {"key_len": 64}


def test_load_and_save_data_handles_missing_and_corrupted_files(tmp_path: Path) -> None:
    missing = str(tmp_path / "missing")
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")

    assert load_and_save_data.load_private_key(missing) is None
    assert load_and_save_data.load_public_key(missing) is None
    assert load_and_save_data.load_encrypt_symmetric_key(missing) == b""
    assert load_and_save_data.read_text_file(missing) == ""
    assert load_and_save_data.read_binary_file(missing) == b""
    assert load_and_save_data.load_json(str(missing)) == {}
    assert load_and_save_data.load_json(str(bad_json)) == {}


def test_get_settings_cli_overrides_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(
        json.dumps(
            {
                "initial_file": "from_json.txt",
                "encrypted_file": "json.bin",
                "public_key": "json_pub.pem",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "-enc",
            "--settings",
            str(settings_path),
            "--init",
            "from_cli.txt",
            "--key_len",
            "64",
        ],
    )

    cfg = main.get_settings()
    assert cfg["mode"] == "enc"
    assert cfg["initial_file"] == "from_cli.txt"
    assert cfg["encrypted_file"] == "json.bin"
    assert cfg["public_key"] == "json_pub.pem"
    assert cfg["key_len"] == 64


@pytest.mark.parametrize(
    ("mode", "expected_call"),
    [
        ("gen", "save_asym_keys"),
        ("enc", "write_binary_file"),
        ("dec", "write_text_file"),
    ],
)
def test_main_modes_dispatch(mode: str, expected_call: str) -> None:
    fake_config = {
        "mode": mode,
        "initial_file": "in.txt",
        "encrypted_file": "out.bin",
        "decrypted_file": "dec.txt",
        "symmetric_key": "sym.enc",
        "public_key": "pub.pem",
        "private_key": "priv.pem",
        "key_len": 128,
    }

    with (
        patch.object(main, "get_settings", return_value=fake_config),
        patch.object(main.generate_key, "generating_asymmetric_key", return_value=("priv", "pub")),
        patch.object(main.generate_key, "generating_symmetric_key", return_value=b"k" * 16),
        patch.object(main.symmetric, "encrypt_text", return_value=b"cipher"),
        patch.object(main.symmetric, "decrypt_text", return_value="plain"),
        patch.object(main.asymmetric, "encrypt_symmetric_key", return_value=b"enc_k"),
        patch.object(main.asymmetric, "decrypt_key", return_value=b"k" * 16),
        patch.object(main, "load_and_save_data", MagicMock()) as mock_io,
    ):
        main.main()
        getattr(mock_io, expected_call).assert_called_once()

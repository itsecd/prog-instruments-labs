import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

import asym
import keygen
import main
import sym
import util


def test_write_and_read_file(tmp_path):
    file_path = tmp_path / "sample.bin"
    payload = b"OPSEC LEVEL: TEHNOLOGII I METODI PROGRAMMIROVANIYA"

    util.write_file(str(file_path), payload)
    result = util.read_file(str(file_path))

    assert result == payload


def test_read_json_file(tmp_path):
    json_path = tmp_path / "config.json"
    expected = {"key_length": "128", "initial_file": "./files/init.txt"}
    json_path.write_text(json.dumps(expected), encoding="utf-8")

    result = util.read_json_file(str(json_path))

    assert result == expected


def test_read_missing_file_raises(tmp_path):
    missing_path = tmp_path / "no_such_file.txt"

    with pytest.raises(FileNotFoundError):
        util.read_file(str(missing_path))


@pytest.mark.parametrize("bits, expected_bytes", [(128, 16), (192, 24), (256, 32),])
def test_volshebniy_kluch_valid_lengths(bits, expected_bytes):
    key = keygen.volshebniy_kluch(bits)

    assert isinstance(key, bytes)
    assert len(key) == expected_bytes


@pytest.mark.parametrize("bad_length", [0, 64, 100, 512, -128])
def test_volshebniy_kluch_invalid_lengths(bad_length):
    with pytest.raises(RuntimeError):
        keygen.volshebniy_kluch(bad_length)


def test_asym_keygen_creates_pem_files(tmp_path):
    pub_path = tmp_path / "pub_key.pem"
    sec_path = tmp_path / "sec_key.pem"

    keygen.asym_keygen(str(pub_path), str(sec_path))

    assert pub_path.exists()
    assert sec_path.exists()
    assert b"BEGIN PUBLIC KEY" in pub_path.read_bytes()
    assert b"PRIVATE KEY" in sec_path.read_bytes()


def test_rsa_encrypt_decrypt_roundtrip(tmp_path):
    pub_path = tmp_path / "pub_key.pem"
    sec_path = tmp_path / "sec_key.pem"
    keygen.asym_keygen(str(pub_path), str(sec_path))
    original_key = keygen.volshebniy_kluch(128)

    encrypted = asym.encrypt_with_public_key(original_key, str(pub_path))
    decrypted = asym.decrypt_with_private_key(encrypted, str(sec_path))

    assert encrypted != original_key
    assert len(encrypted) == 256
    assert decrypted == original_key


@pytest.mark.parametrize(
    "encrypt_fn, decrypt_fn, key_bits",
    [
        (sym.encrypt_data_aes, sym.decrypt_data_aes, 128),
        (sym.encrypt_data_camellia, sym.decrypt_data_camellia, 256),
    ],
)
def test_symmetric_encrypt_decrypt_roundtrip(tmp_path, encrypt_fn, decrypt_fn, key_bits):
    plain_file = tmp_path / "init_file.txt"
    cipher_file = tmp_path / "cipher_text.bin"
    plaintext = "I'm just a chill guy who can improve your chess game. Pick me!".encode("utf-8")
    plain_file.write_bytes(plaintext)
    key = keygen.volshebniy_kluch(key_bits)

    ciphertext = encrypt_fn(str(plain_file), key)
    cipher_file.write_bytes(ciphertext)
    decrypted = decrypt_fn(str(cipher_file), key)

    assert ciphertext != plaintext
    assert decrypted == plaintext


def test_crypto_missing_files_raise(tmp_path):
    missing = str(tmp_path / "missing.bin")
    dummy_key = b"0" * 16

    with pytest.raises(FileNotFoundError):
        asym.encrypt_with_public_key(dummy_key, missing)
    with pytest.raises(FileNotFoundError):
        asym.decrypt_with_private_key(dummy_key, missing)
    with pytest.raises(FileNotFoundError):
        sym.encrypt_data_aes(missing, dummy_key)
    with pytest.raises(FileNotFoundError):
        sym.decrypt_data_camellia(missing, dummy_key)


def test_main_generation_with_mocks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings_path = tmp_path / "setting.json"
    settings = {
        "initial_file": "init.txt",
        "cipher_text": "cipher.bin",
        "decrypted_file": "dec.txt",
        "symmetric_key": "sym_key.bin",
        "public_key": "pub.pem",
        "secret_key": "sec.pem",
        "key_length": "128",
    }
    settings_path.write_text(json.dumps(settings), encoding="utf-8")

    calls = {}

    def fake_asym_keygen(pub, sec):
        calls["rsa_paths"] = (pub, sec)

    def fake_rsa_encrypt(data, pub):
        calls["encrypted_input"] = (data, pub)
        return b"FAKE_ENCRYPTED_SYM_KEY"

    monkeypatch.setattr(keygen, "volshebniy_kluch", lambda bits: b"K" * (bits // 8))
    monkeypatch.setattr(keygen, "asym_keygen", fake_asym_keygen)
    monkeypatch.setattr(asym, "encrypt_with_public_key", fake_rsa_encrypt)
    monkeypatch.setattr(sys, "argv", ["main.py", "-gen", "-aes", "-jp", str(settings_path)])

    main.main()

    assert calls["rsa_paths"] == ("pub.pem", "sec.pem")
    assert calls["encrypted_input"] == (b"K" * 16, "pub.pem")
    assert (tmp_path / "sym_key.bin").read_bytes() == b"FAKE_ENCRYPTED_SYM_KEY"


def test_main_encrypt_and_decrypt_flow(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_file = tmp_path / "init.txt"
    ciph_file = tmp_path / "cipher.bin"
    dec_file = tmp_path / "dec.txt"
    init_file.write_bytes(b"Full CLI pipeline check")

    settings_path = tmp_path / "setting.json"
    settings = {
        "initial_file": str(init_file),
        "cipher_text": str(ciph_file),
        "decrypted_file": str(dec_file),
        "symmetric_key": str(tmp_path / "sym.bin"),
        "public_key": str(tmp_path / "pub.pem"),
        "secret_key": str(tmp_path / "sec.pem"),
        "key_length": "128",
    }
    settings_path.write_text(json.dumps(settings), encoding="utf-8")

    for mode_flag in ("-gen", "-enc", "-dec"):
        monkeypatch.setattr(sys, "argv", ["main.py", mode_flag, "-cam", "-jp", str(settings_path)])
        main.main()

    assert dec_file.read_bytes() == b"Full CLI pipeline check"

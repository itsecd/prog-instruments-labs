import json
import sys

import pytest

import main


def _write_config(tmp_path):
    config = {
        "constants": {
            "sm4_key_size_bytes": 16, "sm4_block_size_bits": 128,
            "rsa_key_size_bits": 2048, "rsa_public_exponent": 65537,
        },
        "paths": {
            "initial_file": "data/secret.txt", "encrypted_file": "data/secret.enc",
            "decrypted_file": "data/decrypted.txt", "symmetric_key": "keys/enc_sym.key",
            "public_key": "keys/public.pem", "secret_key": "keys/private.pem",
        },
    }
    (tmp_path / "settings.json").write_text(json.dumps(config), encoding="utf-8")
    return config


def test_cli_generation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path)
    monkeypatch.setattr(sys, "argv", ["main.py", "-gen"])
    main.main()
    assert (tmp_path / "keys" / "private.pem").exists()
    assert (tmp_path / "keys" / "public.pem").exists()
    assert (tmp_path / "keys" / "enc_sym.key").exists()


def test_cli_missing_config_exits_with_code_1(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["main.py", "-enc", "-c", "nope.json"])
    with pytest.raises(SystemExit) as exc:
        main.main()
    assert exc.value.code == 1


def test_cli_no_mode_exits_with_code_2(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["main.py"])
    with pytest.raises(SystemExit) as exc:
        main.main()
    assert exc.value.code == 2


def test_cli_full_cycle(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path)
    (tmp_path / "data").mkdir()
    plaintext = b"secret message 123"
    (tmp_path / "data" / "secret.txt").write_bytes(plaintext)

    for flag in ["-gen", "-enc", "-dec"]:
        monkeypatch.setattr(sys, "argv", ["main.py", flag])
        main.main()

    assert (tmp_path / "data" / "decrypted.txt").read_bytes() == plaintext


def test_cli_unexpected_error_exits_with_code_1(tmp_path, monkeypatch):
    """Stub a dependency to raise an unexpected error: CLI must exit with code 1."""
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path)

    def boom(config):
        raise RuntimeError("unexpected failure")

    monkeypatch.setattr(main.key_generate, "run_generation", boom)
    monkeypatch.setattr(sys, "argv", ["main.py", "-gen"])
    with pytest.raises(SystemExit) as exc:
        main.main()
    assert exc.value.code == 1
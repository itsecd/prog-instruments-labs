import runpy
import sys

import pytest

import main


def test_file_round_trip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "input.txt"
    original = "Проверка AES и RSA".encode()
    source.write_bytes(original)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["main.py", *args])
        main.main()

    run(
        "gen",
        "--ENC_PATH",
        "key.bin",
        "--OPN_KEY_PATH",
        "pub.pem",
        "--PRV_KEY_PATH",
        "priv.pem",
        "--SIZE",
        "256",
    )
    common = [
        "--PRV_ASYM_KEY_PATH",
        "priv.pem",
        "--ENC_KEY_PATH",
        "key.bin",
        "--ENC_TXT_PATH",
        "encrypted.bin",
    ]
    run("enc", *common, "--TXT_PATH", source.name)
    assert (tmp_path / "encrypted.bin").read_bytes() != original
    run("dec", *common, "--DEC_TXT_PATH", "result.txt")
    assert (tmp_path / "result.txt").read_bytes() == original


def test_entry_point_help(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["main.py", "--help"])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(main.__file__, run_name="__main__")
    assert result.value.code == 0
    assert "{gen,enc,dec}" in capsys.readouterr().out


def test_invalid_size_before_file_creation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "gen",
            "--ENC_PATH",
            "key.bin",
            "--OPN_KEY_PATH",
            "pub.pem",
            "--PRV_KEY_PATH",
            "priv.pem",
            "--SIZE",
            "64",
        ],
    )
    with pytest.raises(ValueError, match="Key size"):
        main.main()
    assert not list(tmp_path.iterdir())

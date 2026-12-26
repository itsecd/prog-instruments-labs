import sys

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

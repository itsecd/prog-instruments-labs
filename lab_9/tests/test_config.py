from shutil import copyfile

import pytest

from config import CONFIG_DIR, ConfigError, load_config, load_layer
from main import argparsing


def test_layers():
    base = load_layer(CONFIG_DIR / "base.yaml")
    dev = load_config("dev", {})
    prod = load_config("prod", {})
    assert base.aes_bits == dev["aes_bits"] == prod["aes_bits"] == 256
    assert dev["log_level"] == "DEBUG"
    assert prod["log_level"] == base.log_level == "INFO"
    assert dev["log_backups"] == base.log_backups == 3
    assert prod["log_backups"] == 5
    assert dev["private_key"] == "data/dev/private.pem"
    assert prod["private_key"] == "data/prod/private.pem"


def test_cli_overrides_only_explicit_values(tmp_path):
    copyfile(CONFIG_DIR / "base.yaml", tmp_path / "base.yaml")
    (tmp_path / "dev.yaml").write_text(
        "aes_bits: 192\ndata_dir: custom\n", encoding="utf-8"
    )
    assert load_config("dev", {}, tmp_path)["aes_bits"] == 192
    args = vars(argparsing(["gen", "--SIZE", "128", "--ENC_PATH", "custom.bin"]))
    assert args.pop("scenario") == "gen"
    cfg = load_config(args.pop("env"), args, tmp_path)
    assert cfg["aes_bits"] == 128
    assert cfg["encrypted_key"] == "custom.bin"
    assert cfg["public_key"] == "custom/public.pem"


def test_environment_selection():
    assert argparsing(["--env", "prod", "enc"]).env == "prod"
    assert argparsing(["dec", "--env", "prod"]).env == "prod"
    with pytest.raises(SystemExit) as exc:
        argparsing(["gen", "--env", "unknown"])
    assert exc.value.code == 2


def test_missing_and_broken_yaml(tmp_path):
    with pytest.raises(ConfigError, match="base.yaml"):
        load_config("dev", {}, tmp_path)
    copyfile(CONFIG_DIR / "base.yaml", tmp_path / "base.yaml")
    with pytest.raises(ConfigError, match="dev.yaml"):
        load_config("dev", {}, tmp_path)
    (tmp_path / "dev.yaml").write_text("log_level: [", encoding="utf-8")
    with pytest.raises(ConfigError, match="YAML"):
        load_config("dev", {}, tmp_path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("aes_bits", 64),
        ("log_level", "BAD"),
        ("log_max_bytes", 0),
        ("log_backups", -1),
        ("input_file", " "),
    ],
)
def test_invalid_settings(field, value):
    with pytest.raises(ConfigError, match=field):
        load_config("prod", {field: value})

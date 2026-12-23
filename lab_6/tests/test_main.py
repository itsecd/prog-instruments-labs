"""Тесты точки входа: диалог, аргументы, режимы и полный цикл."""

import json
import sys
from pathlib import Path
from unittest import mock

import pytest

import main
from settings import Settings


def test_prompt_paths_keeps_defaults_on_empty_input(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = dict(settings)
    monkeypatch.setattr("builtins.input", lambda _prompt: "")

    result = main.prompt_paths(settings)

    assert result == original


def test_prompt_paths_overrides_entered_paths(settings: Settings) -> None:
    answers = iter(["my/private.pem", "", "my/sym.bin"])
    with mock.patch(
        "builtins.input", side_effect=lambda _prompt: next(answers)
    ) as fake:
        result = main.prompt_paths(settings)

    assert fake.call_count == 3
    assert result["private_key"] == "my/private.pem"
    assert result["public_key"] == settings["public_key"]
    assert result["symmetric_key"] == "my/sym.bin"


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--private-key", "p.pem"], {"private_key": "p.pem"}),
        (["--public-key", "pub.pem"], {"public_key": "pub.pem"}),
        (["--symmetric-key", "s.bin"], {"symmetric_key": "s.bin"}),
        (["--key-size", "128"], {"key_size": 128}),
        ([], {}),
    ],
)
def test_apply_overrides(
    settings: Settings, argv: list[str], expected: dict[str, object]
) -> None:
    args = main.build_parser().parse_args(["--enc", "config.json", *argv])
    before = dict(settings)

    result = main.apply_overrides(settings, args)

    assert dict(result) == {**before, **expected}


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--gen", "a.json", "--enc", "b.json"],
        ["--enc", "a.json", "--key-size", "100"],
    ],
)
def test_parser_rejects_bad_arguments(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main.build_parser().parse_args(argv)
    assert error.value.code == 2


def test_generation_mode_order(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Шаги генерации идут в нужном порядке, криптография подменена."""
    monkeypatch.setattr("builtins.input", lambda _prompt: "")
    manager = mock.Mock()
    manager.make_rsa_keys.return_value = ("PRIVATE", "PUBLIC")
    manager.make_3des_key.return_value = b"sym"
    manager.wrap_key.return_value = b"wrapped"
    for name in (
        "dump_json",
        "make_3des_key",
        "make_rsa_keys",
        "dump_private_key",
        "dump_public_key",
        "wrap_key",
        "dump_blob",
    ):
        monkeypatch.setattr(main, name, getattr(manager, name))

    main.generation_mode(settings, str(tmp_path / "config.json"))

    assert [call[0] for call in manager.mock_calls] == [
        "dump_json",
        "make_3des_key",
        "make_rsa_keys",
        "dump_private_key",
        "dump_public_key",
        "wrap_key",
        "dump_blob",
    ]
    manager.make_3des_key.assert_called_once_with(192)
    manager.wrap_key.assert_called_once_with(b"sym", "PUBLIC")
    manager.dump_blob.assert_called_once_with(
        settings["symmetric_key"], b"wrapped"
    )


def run_main(monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["main.py", *argv])
    main.main()


def test_full_cycle(
    settings: Settings,
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Интеграционный тест: gen -> enc -> dec возвращает исходный текст."""
    text = "Чёрный вечер.\nБелый снег.\n".encode()
    Path(settings["input_file"]).write_bytes(text)
    monkeypatch.setattr("builtins.input", lambda _prompt: "")

    run_main(monkeypatch, "--gen", str(config_file))
    run_main(monkeypatch, "--enc", str(config_file))
    run_main(monkeypatch, "--dec", str(config_file))

    assert Path(settings["decrypted_file"]).read_bytes() == text
    assert Path(settings["encrypted_file"]).read_bytes() != text
    output = capsys.readouterr().out
    assert "Генерация завершена" in output
    assert "Дешифрование завершено" in output


def test_main_key_size_override(
    settings: Settings, config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("builtins.input", lambda _prompt: "")
    with mock.patch.object(
        main, "make_3des_key", wraps=main.make_3des_key
    ) as spy:
        run_main(monkeypatch, "--gen", str(config_file), "--key-size", "128")

    spy.assert_called_once_with(128)
    saved = json.loads(config_file.read_text(encoding="utf-8"))
    assert saved["key_size"] == 128


@pytest.mark.parametrize("mode", ["--enc", "--dec"])
def test_main_reports_missing_keys(
    config_file: Path,
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as error:
        run_main(monkeypatch, mode, str(config_file))

    assert error.value.code == 1
    assert "Файл не найден" in capsys.readouterr().out


def test_main_reports_bad_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"key_size": "big"}), encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        run_main(monkeypatch, "--enc", str(config))

    assert error.value.code == 1
    assert "key_size" in capsys.readouterr().out

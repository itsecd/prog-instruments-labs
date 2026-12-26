"""Временные файлы и изоляция ошибок ввода-вывода."""

from pathlib import Path
from unittest.mock import patch

import pytest

from lab_6 import main
from lab_6.io_utils import read_file, write_file


def test_read_bom(paths, anna, ivan):
    source, _ = paths

    assert read_file(source) == f"{anna}\n\n{ivan}"


def test_invalid_utf8(tmp_path):
    source = tmp_path / "broken.txt"
    source.write_bytes(b"\xff\xfe\xff")

    with pytest.raises(UnicodeDecodeError):
        read_file(source)


def test_write_separator(paths, anna, ivan):
    _, target = paths

    write_file(target, [anna, ivan])

    assert target.read_text(encoding="utf-8") == f"{anna}\n\n{ivan}"


def test_no_matches_writes_empty_file(paths, ivan):
    source, target = paths
    source.write_text(ivan, encoding="utf-8")
    target.write_text("старый результат", encoding="utf-8")

    assert main.process_file(source, target) == 0
    assert target.read_bytes() == b""


def test_input_cannot_be_overwritten(paths):
    source, _ = paths
    before = source.read_bytes()

    with pytest.raises(ValueError, match="должны различаться"):
        main.process_file(source, source)

    assert source.read_bytes() == before


def test_read_failure_prevents_writing(paths):
    with (
        patch.object(main, "read_file", side_effect=PermissionError("чтение")) as read,
        patch.object(main, "write_file") as write,
        pytest.raises(PermissionError, match="чтение"),
    ):
        main.process_file(*paths)

    read.assert_called_once_with(paths[0])
    write.assert_not_called()


def test_write_failure_is_propagated(paths, anna):
    with (
        patch.object(main, "write_file", side_effect=OSError("диск заполнен")) as write,
        pytest.raises(OSError, match="диск заполнен"),
    ):
        main.process_file(*paths)

    write.assert_called_once_with(paths[1], [anna])


def test_full_dataset(tmp_path):
    source = Path(main.__file__).with_name("data.txt")
    target = tmp_path / "out.txt"

    count = main.process_file(source, target)
    forms = main.split_forms(target.read_text(encoding="utf-8"))

    assert count == len(forms) == 7
    assert [row.splitlines()[0] for row in forms] == [
        "4)",
        "22)",
        "45)",
        "55)",
        "63)",
        "76)",
        "93)",
    ]


def test_same_file_link(paths):
    """Проверка двух имён одного файла без создания ссылок на диске."""
    source, target = paths
    target.write_text("старые данные", encoding="utf-8")

    with (
        patch.object(Path, "samefile", return_value=True) as samefile,
        pytest.raises(ValueError, match="должны различаться"),
    ):
        main.process_file(source, target)

    samefile.assert_called_once_with(target)
    assert target.read_text(encoding="utf-8") == "старые данные"

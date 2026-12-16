import os
import csv
import pytest
from unittest.mock import MagicMock
import uno
from uno import TransportAudioManager, validate_arguments, parse_arguments


def test_create_annotation_no_files_returns_false(tmp_path, monkeypatch):
    mgr = TransportAudioManager(str(tmp_path / "snd"), str(tmp_path / "ann.csv"))
    monkeypatch.setattr(mgr.downloader, "get_downloaded_files_info", MagicMock(return_value=[]))
    assert mgr.create_annotation() is False


def test_create_annotation_writes_sorted_csv(tmp_path, monkeypatch):
    mgr = TransportAudioManager(str(tmp_path / "snd"), str(tmp_path / "ann.csv"))
    files = [
        {"filename": "b.mp3", "absolute_path": "/b", "relative_path": "b"},
        {"filename": "a.mp3", "absolute_path": "/a", "relative_path": "a"},
    ]
    monkeypatch.setattr(mgr.downloader, "get_downloaded_files_info", MagicMock(return_value=files))
    assert mgr.create_annotation() is True
    with open(mgr.annotation_file, encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["filename", "absolute_path", "relative_path"]
    assert rows[1][0] == "a.mp3"
    assert rows[2][0] == "b.mp3"


def test_create_annotation_exception_returns_false(tmp_path, monkeypatch):
    mgr = TransportAudioManager(str(tmp_path / "snd"), str(tmp_path / "ann.csv"))
    monkeypatch.setattr(mgr.downloader, "get_downloaded_files_info", MagicMock(side_effect=Exception("x")))
    assert mgr.create_annotation() is False


def test_download_transport_sounds_delegates(tmp_path, monkeypatch):
    mgr = TransportAudioManager(str(tmp_path / "snd"), str(tmp_path / "ann.csv"))
    monkeypatch.setattr(mgr.downloader, "download_transport_audio", MagicMock(return_value=7))
    assert mgr.download_transport_sounds(7) == 7


@pytest.mark.parametrize("count,expected", [(49, False), (50, True), (1000, True), (1001, False)])
def test_validate_arguments_count_bounds(tmp_path, count, expected):
    args = MagicMock()
    args.count = count
    args.output_dir = str(tmp_path / "out")
    assert validate_arguments(args) is expected


def test_validate_arguments_unwritable_dir(tmp_path, monkeypatch):
    args = MagicMock()
    args.count = 100
    args.output_dir = str(tmp_path / "out")
    monkeypatch.setattr(uno.os, "makedirs", MagicMock(side_effect=OSError("denied")))
    assert validate_arguments(args) is False


def test_parse_arguments(monkeypatch):
    monkeypatch.setattr("sys.argv", ["prog", "--output_dir", "o", "--csv_path", "c", "--count", "60"])
    args = parse_arguments()
    assert args.output_dir == "o"
    assert args.csv_path == "c"
    assert args.count == 60


def test_demonstrate_iterator_no_file(tmp_path, capsys):
    mgr = TransportAudioManager(str(tmp_path / "snd"), str(tmp_path / "missing.csv"))
    mgr.demonstrate_iterator()
    assert "не найден" in capsys.readouterr().out


def test_demonstrate_iterator_with_file(tmp_path, capsys):
    f = tmp_path / "a.mp3"
    f.write_bytes(b"x")
    ann = tmp_path / "ann.csv"
    with open(ann, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "absolute_path", "relative_path"])
        w.writerow(["a.mp3", str(f), "a.mp3"])
    mgr = TransportAudioManager(str(tmp_path / "snd"), str(ann))
    mgr.demonstrate_iterator()
    assert "Всего файлов" in capsys.readouterr().out


def test_main_not_enough_files_exits(tmp_path, monkeypatch):
    args = MagicMock()
    args.count = 60
    args.output_dir = str(tmp_path / "o")
    args.csv_path = str(tmp_path / "c.csv")
    monkeypatch.setattr(uno, "parse_arguments", MagicMock(return_value=args))
    monkeypatch.setattr(uno, "validate_arguments", MagicMock(return_value=True))
    monkeypatch.setattr(uno.TransportAudioManager, "download_transport_sounds", MagicMock(return_value=10))
    with pytest.raises(SystemExit) as e:
        uno.main()
    assert e.value.code == 1


def test_main_annotation_fail_exits(tmp_path, monkeypatch):
    args = MagicMock()
    args.count = 60
    args.output_dir = str(tmp_path / "o")
    args.csv_path = str(tmp_path / "c.csv")
    monkeypatch.setattr(uno, "parse_arguments", MagicMock(return_value=args))
    monkeypatch.setattr(uno, "validate_arguments", MagicMock(return_value=True))
    monkeypatch.setattr(uno.TransportAudioManager, "download_transport_sounds", MagicMock(return_value=60))
    monkeypatch.setattr(uno.TransportAudioManager, "create_annotation", MagicMock(return_value=False))
    with pytest.raises(SystemExit) as e:
        uno.main()
    assert e.value.code == 1


def test_main_success_runs(tmp_path, monkeypatch):
    args = MagicMock()
    args.count = 60
    args.output_dir = str(tmp_path / "o")
    args.csv_path = str(tmp_path / "c.csv")
    monkeypatch.setattr(uno, "parse_arguments", MagicMock(return_value=args))
    monkeypatch.setattr(uno, "validate_arguments", MagicMock(return_value=True))
    monkeypatch.setattr(uno.TransportAudioManager, "download_transport_sounds", MagicMock(return_value=60))
    monkeypatch.setattr(uno.TransportAudioManager, "create_annotation", MagicMock(return_value=True))
    monkeypatch.setattr(uno.TransportAudioManager, "demonstrate_iterator", MagicMock(return_value=None))
    uno.main()
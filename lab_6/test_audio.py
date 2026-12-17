"""Offline tests for the original audio pipeline."""

import csv
import os
from unittest.mock import Mock, call

import pytest
import requests

import downloader
import main
import parser_module as parser
from iterator_module import AudioIterator


@pytest.mark.parametrize(
    ("text", "expected"), [(" 2:03 ", 123), ("00:00", 0), ("1:2:3", 0), ("bad", 0)]
)
def test_duration(text, expected):
    assert parser.parse_duration(text) == expected


def player(url, time):
    return (
        f'<div data-test-id="audio-player" data-audio-player-preview-url-value="{url}"></div>'
        f'<div data-test-id="duration">{time}</div>'
    )


@pytest.fixture
def fetch(monkeypatch):
    mock = Mock()
    monkeypatch.setattr(requests, "get", mock)
    monkeypatch.setattr(parser, "CATEGORIES", ["nature", "urban"])
    monkeypatch.setattr(parser.random, "shuffle", lambda items: None)
    return mock


def test_filter_and_deduplicate(fetch):
    fetch.return_value.text = "".join(
        player(url, t)
        for url, t in [
            ("short.mp3", "0:10"),
            ("x.wav", "0:20"),
            ("ok.mp3", "0:11"),
            ("ok.mp3", "0:50"),
        ]
    )
    assert parser.collect_audio_links(10, 2) == ["ok.mp3"]


def test_stop_after_first_category(fetch):
    fetch.return_value.text = player("one.mp3", "1:00") + player("two.mp3", "1:10")
    assert parser.collect_audio_links(0, 1) == ["one.mp3"]
    fetch.assert_called_once()


def test_retry_next_category(fetch):
    fetch.side_effect = [requests.Timeout(), Mock(text=player("ok.mp3", "0:59"))]
    assert parser.collect_audio_links(5, 1) == ["ok.mp3"]


def test_no_work_for_empty_request(fetch):
    assert parser.collect_audio_links(0, 0) == []
    fetch.assert_not_called()


def test_streamed_download(fetch, tmp_path):
    target = tmp_path / "nested"
    fetch.return_value.iter_content.return_value = [b"ab", b"cd"]
    assert downloader.download_files(["url"], str(target)) == [
        str(target / "audio_1.mp3")
    ]
    assert (target / "audio_1.mp3").read_bytes() == b"abcd"
    assert fetch.call_args == call("url", stream=True, timeout=10)


def test_http_error_skips_file(fetch, tmp_path):
    bad = Mock()
    bad.raise_for_status.side_effect = requests.HTTPError()
    good = Mock()
    good.iter_content.return_value = [b"hi"]
    fetch.side_effect = [bad, good]
    assert downloader.download_files(["bad", "good"], str(tmp_path)) == [
        str(tmp_path / "audio_2.mp3")
    ]
    assert not (tmp_path / "audio_1.mp3").exists()


def test_annotation_columns(tmp_path):
    clip = tmp_path / "песня,1.mp3"
    path = tmp_path / "index.csv"
    downloader.create_csv([str(clip)], str(path))
    with path.open(encoding="utf-8", newline="") as stream:
        assert list(csv.reader(stream)) == [
            ["absolute_path", "relative_path"],
            [str(clip), os.path.relpath(clip)],
        ]


def test_csv_iterator(tmp_path):
    path = tmp_path / "index.csv"
    downloader.create_csv(["a.mp3", "b.mp3"], str(path))
    assert list(AudioIterator(str(path))) == [
        os.path.abspath(p) for p in ("a.mp3", "b.mp3")
    ]


def test_directory_iterator(tmp_path):
    (tmp_path / "a.mp3").touch()
    (tmp_path / "ignore.txt").touch()
    assert list(AudioIterator(str(tmp_path))) == [str(tmp_path / "a.mp3")]


def test_missing_source(tmp_path):
    with pytest.raises(ValueError, match="Неверный источник"):
        AudioIterator(str(tmp_path / "missing"))


def test_csv_write_error(tmp_path, capsys):
    downloader.create_csv([], str(tmp_path))
    assert "Ошибка" in capsys.readouterr().out


@pytest.mark.parametrize("count", [49, 1001])
def test_bad_limit(monkeypatch, fetch, count, capsys):
    monkeypatch.setattr(
        "sys.argv",
        ["main", "--save_path", "clips", "--csv_path", "out", "--count", str(count)],
    )
    main.main()
    fetch.assert_not_called()
    assert "от 50 до 1000" in capsys.readouterr().out


def test_cli_pipeline(tmp_path, monkeypatch, fetch):
    path = tmp_path / "index.csv"
    monkeypatch.setattr(
        "sys.argv",
        [
            "main",
            "--save_path",
            str(tmp_path),
            "--csv_path",
            str(path),
            "--count",
            "50",
        ],
    )
    monkeypatch.setattr(main, "collect_audio_links", Mock(return_value=["clip"]))
    fetch.return_value.iter_content.return_value = [b"audio"]
    main.main()
    assert list(AudioIterator(str(path))) == [str(tmp_path / "audio_1.mp3")]

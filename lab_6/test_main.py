import csv
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from bs4 import BeautifulSoup

import main
from main import (
    FileIterator,
    build_url,
    extract_audio_urls,
    write_csv_annotation,
)


def test_build_url():
    result = build_url("rain")

    assert result == "https://mixkit.co/free-sound-effects/rain/"


@pytest.mark.parametrize(
    ("html", "expected"),
    [
        ('<div data-audio="sound.mp3"></div>', ["sound.mp3"]),
        ('<div data-audio=""></div>', []),
        ("<div></div>", []),
    ],
)
def test_extract_audio_urls(html, expected):
    soup = BeautifulSoup(html, "html.parser")

    result = extract_audio_urls(soup, "data-audio")

    assert result == expected


def test_write_csv_annotation(tmp_path):
    sound = tmp_path / "rain.mp3"
    sound.touch()
    csv_path = tmp_path / "annotation.csv"

    write_csv_annotation([sound], csv_path, tmp_path)

    with csv_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert rows == [
        {
            "filename": "rain.mp3",
            "absolute_path": str(sound.resolve()),
            "relative_path": "rain.mp3",
        }
    ]


def test_file_iterator_finds_mp3(tmp_path):
    first = tmp_path / "rain.mp3"
    first.touch()

    nested = tmp_path / "nested"
    nested.mkdir()
    second = nested / "wind.mp3"
    second.touch()

    (tmp_path / "notes.txt").touch()

    result = list(FileIterator(tmp_path))

    assert set(result) == {first, second}


def test_file_iterator_reject_source():
    with pytest.raises(TypeError, match="Source must be path"):
        FileIterator("sounds")


def test_file_iterator_rejects_missing_path(tmp_path):
    missing = tmp_path / "missing"

    with pytest.raises(ValueError, match="Source must be dir or csv file"):
        FileIterator(missing)


def test_fetch_html(monkeypatch):
    def fake_get(url, headers):
        return SimpleNamespace(text="<h1>Rain</h1>")

    monkeypatch.setattr(main.requests, "get", fake_get)

    soup = main.fetch_html("https://example.com")

    assert soup.h1.text == "Rain"


def test_download_mp3(tmp_path):
    url = "https://example.com"
    audio_url = "https://example.com/rain.mp3"
    selector = "data-audio"
    out_dir = tmp_path / "sounds"

    html = f'<div data-audio="{audio_url}"></div>'
    soup = BeautifulSoup(html, "html.parser")

    response = Mock()
    response.content = b"fake mp3 data"

    with patch("main.fetch_html", return_value=soup) as mock_fetch:
        with patch("main.requests.get", return_value=response) as mock_get:
            result = main.download_mp3(url, selector, out_dir)

    expected_file = out_dir / "rain.mp3"

    assert result == [expected_file]
    assert expected_file.exists()
    assert expected_file.read_bytes() == b"fake mp3 data"

    mock_fetch.assert_called_once_with(url)
    mock_get.assert_called_once_with(audio_url)

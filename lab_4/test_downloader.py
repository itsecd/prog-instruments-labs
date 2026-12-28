import csv
from unittest.mock import MagicMock

import requests

from config import CSV_HEADERS
from downloader import MusicDownloader
from utils import create_safe_filename, get_duration_from_url, parse_duration

URL = "https://assets.mixkit.co/song-75sec.mp3?token=1"


def test_helpers():
    assert (
        create_safe_filename(base_name="song a.mp3", genre="rock", index=3)
        == "rock_003_song_a.mp3"
    )
    assert get_duration_from_url(URL) == "1:15"
    assert get_duration_from_url("https://assets.mixkit.co/1min05.mp3") == "1:05"
    assert get_duration_from_url("track.mp3") == parse_duration("") == "unknown"


def test_sources_and_domains():
    html = f'<script type="application/ld+json">{{"url":"{URL}"}}</script><audio src="{URL}"><a href="https://mixkit.co.example/a.mp3">a</a><a href="/b.mp3">b</a>'
    assert MusicDownloader().parse_mp3_urls(html) == [URL, "https://mixkit.co/b.mp3"]


def test_genre(tmp_path, monkeypatch):
    client = MusicDownloader({"max_pages": 2, "min_delay": 0, "max_delay": 0})
    monkeypatch.setattr(client, "get_html", lambda url: f'<audio src="{URL}">')

    def download(url, path):
        from pathlib import Path

        Path(path).write_bytes(b"x" * 2048)
        return True

    monkeypatch.setattr(client, "download_mp3", download)
    catalog = tmp_path / "nested" / "catalog.csv"
    args = ("rock", str(tmp_path), str(catalog), 1, 2)
    assert client.process_genre(*args) == 1
    client.csv_init(str(catalog))
    assert client.process_genre(*args) == 0
    with catalog.open(encoding="utf-8") as file:
        header, row = csv.reader(file)
    assert header == CSV_HEADERS
    assert row == [
        "rock",
        str(tmp_path / "rock_001_song-75sec.mp3"),
        "rock_001_song-75sec.mp3",
        URL,
        "rock_001_song-75sec.mp3",
        "1:15",
    ]


def test_stream_cleanup(tmp_path):
    client = MusicDownloader({"retry_attempts": 1})
    client.session = MagicMock()
    context = client.session.get.return_value
    response = context.__enter__.return_value
    response.status_code = 200
    target = tmp_path / "track.mp3"
    target.write_bytes(b"old")
    response.headers = {"Content-Length": "10"}
    assert not client.download_mp3(URL, str(target))
    context.__exit__.assert_called_once()
    response.headers = {"Content-Length": "4096"}
    response.iter_content.return_value = [b"x" * 2048]
    assert not client.download_mp3(URL, str(target))
    response.iter_content.side_effect = requests.ConnectionError()
    assert not client.download_mp3(URL, str(target))
    assert target.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [target]
    response.iter_content.side_effect = None
    response.iter_content.return_value = [b"a" * 4096]
    assert client.download_mp3(URL, str(target))
    assert target.read_bytes() == b"a" * 4096
    assert context.__exit__.call_count == 4

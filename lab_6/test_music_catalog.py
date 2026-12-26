from io import StringIO
from pathlib import Path
from typing import Self

import pytest
import requests

from lab_6.music_catalog import (
    MusicDownloader,
    Track,
    annotation_rows,
    extract_mp3_urls,
    make_filename,
    parse_duration,
    read_catalog,
)


@pytest.mark.parametrize(
    ("raw", "seconds"),
    [("95", 95), ("2:03", 123), ("1:02:03", 3723)],
)
def test_parse_duration_accepts_supported_forms(raw: str, seconds: int) -> None:
    assert parse_duration(raw) == seconds


@pytest.mark.parametrize("raw", ["", "2:60", "1:70:10", "x:y", "-1"])
def test_parse_duration_rejects_invalid_values(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_duration(raw)


def test_make_filename_sanitizes_path_and_extension() -> None:
    actual = make_filename("lo-fi / chill", "https://cdn.test/a%20song.wav", 4)

    assert actual == "lo-fi_chill_004_a_song.mp3"


def test_extract_mp3_urls_filters_hosts_and_deduplicates() -> None:
    html = """
    <audio src="https://assets.mixkit.co/a.mp3"></audio>
    <a href="https://assets.mixkit.co/a.mp3">duplicate</a>
    <a href="https://evil.test/mixkit-b.mp3">outside</a>
    <a href="/relative/c.mp3">relative</a>
    """

    assert extract_mp3_urls(html, "https://mixkit.co/music/") == [
        "https://assets.mixkit.co/a.mp3",
        "https://mixkit.co/relative/c.mp3",
    ]


def test_read_catalog_parses_rows_and_rejects_missing_columns() -> None:
    rows = read_catalog(StringIO("genre,url,filename\nambient,https://x/a.mp3,a.mp3\n"))
    assert rows == [Track("ambient", "https://x/a.mp3", "a.mp3")]

    with pytest.raises(ValueError, match="колонки"):
        read_catalog(StringIO("genre,url\nambient,https://x/a.mp3\n"))


class FakeResponse:
    def __init__(self, body: bytes = b"audio bytes", content_type: str = "audio/mpeg") -> None:
        self.body = body
        self.headers = {"Content-Type": content_type}
        self.text = body.decode("utf-8", errors="replace")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int) -> list[bytes]:
        assert chunk_size == 8192
        return [self.body[:4], self.body[4:]]


class FakeSession:
    def __init__(self, responses: list[object]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, dict[str, object]]] = []

    def get(self, url: str, **kwargs: object) -> FakeResponse:
        self.calls.append((url, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        assert isinstance(response, FakeResponse)
        return response


def test_fetch_html_checks_content_type_and_uses_timeout() -> None:
    session = FakeSession([FakeResponse(b"<html />", "text/html; charset=utf-8")])
    downloader = MusicDownloader(session)  # type: ignore[arg-type]

    assert downloader.fetch_html("https://mixkit.co") == "<html />"
    assert session.calls[0][1]["timeout"] == 10


def test_download_file_retries_and_publishes_complete_file(tmp_path: Path) -> None:
    session = FakeSession([requests.Timeout("temporary"), FakeResponse(b"complete mp3")])
    downloader = MusicDownloader(session, attempts=2)  # type: ignore[arg-type]
    destination = tmp_path / "genre" / "track.mp3"

    assert downloader.download_file("https://assets.mixkit.co/track.mp3", destination)
    assert destination.read_bytes() == b"complete mp3"
    assert len(session.calls) == 2
    assert not list(destination.parent.glob("*.part"))


def test_annotation_rows_preserve_track_fields() -> None:
    track = Track("ambient", "https://assets.mixkit.co/a.mp3", "a.mp3")

    assert annotation_rows([track]) == [
        {"genre": "ambient", "url": "https://assets.mixkit.co/a.mp3", "filename": "a.mp3"}
    ]

"""Юнит-тесты для регулярных выражений модуля track_parser."""

from pathlib import Path

import pytest
from track_parser import (
    export_tracks_to_csv,
    parse_media_url,
    parse_track_metadata,
    parse_user_message,
)


def test_parse_user_message_with_and_without_album() -> None:
    url, album = parse_user_message("https://youtu.be/dQw4w9WgXcQ   Мой Альбом  ")
    assert url == "https://youtu.be/dQw4w9WgXcQ"
    assert album == "Мой Альбом"

    url_only, no_album = parse_user_message("https://youtube.com/watch?v=dQw4w9WgXcQ")
    assert url_only == "https://youtube.com/watch?v=dQw4w9WgXcQ"
    assert no_album is None


def test_parse_user_message_invalid() -> None:
    with pytest.raises(ValueError):
        parse_user_message("просто текст без ссылки")


@pytest.mark.parametrize(
    ("url", "expected_platform", "expected_id"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=12s", "youtube", "dQw4w9WgXcQ"),
        ("https://youtu.be/9bZkp7q19f0", "youtube", "9bZkp7q19f0"),
        ("https://youtube.com/shorts/abcdefghijk", "youtube", "abcdefghijk"),
        (
            "https://soundcloud.com/saluki/og-buda-feat",
            "soundcloud",
            "saluki/og-buda-feat",
        ),
    ],
)
def test_parse_media_url_valid(
    url: str, expected_platform: str, expected_id: str
) -> None:
    assert parse_media_url(url) == (expected_platform, expected_id)


def test_parse_media_url_unsupported() -> None:
    with pytest.raises(ValueError):
        parse_media_url("https://example.com/audio.mp3")


def test_parse_track_metadata_full() -> None:
    track = parse_track_metadata(
        raw_message="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        raw_title="OG Buda - Дофамин (feat. 163ONMYNECK) [Slowed] (Official Video)",
        description='Provided to YouTube\n"FREERIO 2"\n℗ 2022',
    )
    assert track.platform == "youtube"
    assert track.media_id == "dQw4w9WgXcQ"
    assert track.artist == "OG Buda"
    assert track.title == "Дофамин"
    assert track.featured_artists == "163ONMYNECK"
    assert track.version == "Slowed"
    assert track.album == "FREERIO 2"
    assert track.release_year == "2022"


def test_export_tracks_to_csv(tmp_path: Path) -> None:
    track = parse_track_metadata(
        raw_message="https://youtu.be/9bZkp7q19f0 Hajime",
        raw_title="Miyagi - Колибри (Official Audio)",
        description="2017",
    )
    csv_file = tmp_path / "out.csv"
    export_tracks_to_csv([track], csv_file)

    content = csv_file.read_text(encoding="utf-8")
    assert "platform,media_id,url,artist,title" in content
    assert "youtube,9bZkp7q19f0" in content
    assert "Miyagi,Колибри" in content

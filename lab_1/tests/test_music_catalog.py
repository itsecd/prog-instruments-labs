from pathlib import Path

import pytest

from music_catalog import (
    Track,
    format_duration,
    parse_duration,
    read_catalog,
    safe_filename,
    write_catalog,
)


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("0:00", 0), ("2:05", 125), ("12:59", 779)],
)
def test_parse_duration(text: str, seconds: int) -> None:
    assert parse_duration(text) == seconds


def test_parse_duration_rejects_bad_seconds() -> None:
    with pytest.raises(ValueError, match="меньше 60"):
        parse_duration("1:60")


def test_safe_filename_removes_url_path_characters() -> None:
    assert safe_filename("https://example.test/a%20song.mp3", "ambient", 2) == (
        "ambient_002_a_20song.mp3"
    )


def test_catalog_round_trip_is_atomic(tmp_path: Path) -> None:
    destination = tmp_path / "nested" / "tracks.csv"
    rows = [Track("ambient", "https://example.test/a.mp3", "a.mp3", 65)]

    assert write_catalog(rows, destination) == 1
    assert list(read_catalog(destination)) == rows


def test_missing_columns_are_reported(tmp_path: Path) -> None:
    source = tmp_path / "bad.csv"
    source.write_text(
        "genre,url\nambient,https://example.test/a.mp3\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="колонки"):
        list(read_catalog(source))


def test_format_duration_rejects_negative_values() -> None:
    with pytest.raises(ValueError, match="отрицательной"):
        format_duration(-1)

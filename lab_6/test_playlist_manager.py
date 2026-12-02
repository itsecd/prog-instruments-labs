import io
import json
from email.message import Message
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

import pytest

from lab_6.playlist_manager import (
    Playlist,
    RemoteSyncClient,
    Track,
    format_duration,
    parse_duration,
)


@pytest.fixture
def sample_tracks() -> list[Track]:
    return [
        Track(
            "t1", "Дофамин (feat. 163ONMYNECK)", "OG Buda", 165, "FREERIO 2", plays=42
        ),
        Track("t2", "ОГНЕЙ", "SALUKI", 214, "WILD EA$T", plays=85),
        Track("t3", "Симфония №5", "Бетховен", 3720, "Классика", plays=12),
    ]


@pytest.mark.parametrize(
    ("raw_value", "expected_seconds"),
    [
        (0, 0),
        (185, 185),
        ("00:45", 45),
        ("03:34", 214),
        ("1:02:00", 3720),
    ],
)
def test_parse_duration_valid(raw_value: str | int, expected_seconds: int) -> None:
    assert parse_duration(raw_value) == expected_seconds


@pytest.mark.parametrize("invalid_value", [-5, "abc", "12:75", "99:10", "12:34:56:78"])
def test_parse_duration_invalid_raises(invalid_value: str | int) -> None:
    with pytest.raises(ValueError):
        parse_duration(invalid_value)


@pytest.mark.parametrize(
    ("seconds", "expected_str"),
    [
        (0, "00:00"),
        (65, "01:05"),
        (3720, "1:02:00"),
    ],
)
def test_format_duration(seconds: int, expected_str: str) -> None:
    assert format_duration(seconds) == expected_str


def test_format_duration_negative_raises() -> None:
    with pytest.raises(ValueError):
        format_duration(-1)


def test_track_clean_title_and_search(sample_tracks: list[Track]) -> None:
    track = sample_tracks[0]
    assert track.clean_title == "Дофамин"
    assert track.formatted_duration == "02:45"
    assert track.matches("") is True
    assert track.matches("buda") is True
    assert track.matches("freerio") is True
    assert track.matches("miyagi") is False


def test_playlist_deduplication_and_removal(sample_tracks: list[Track]) -> None:
    with pytest.raises(ValueError):
        Playlist("   ")

    playlist = Playlist("Избранное", tracks=sample_tracks)
    assert len(playlist.tracks) == 3
    assert playlist.total_duration == 165 + 214 + 3720

    assert playlist.add_track(sample_tracks[0]) is False
    assert len(playlist.tracks) == 3

    assert playlist.remove_track("t2") is True
    assert playlist.remove_track("unknown-id") is False
    assert len(playlist.tracks) == 2


def test_playlist_search_and_top_tracks(sample_tracks: list[Track]) -> None:
    playlist = Playlist("Моя волна", tracks=sample_tracks)

    found = playlist.search("saluki")
    assert [t.track_id for t in found] == ["t2"]

    top_two = playlist.top_tracks(limit=2)
    assert [t.track_id for t in top_two] == ["t2", "t1"]

    with pytest.raises(ValueError):
        playlist.top_tracks(limit=0)


def test_playlist_json_roundtrip(tmp_path: Path, sample_tracks: list[Track]) -> None:
    export_file = tmp_path / "nested" / "playlist.json"
    original = Playlist("Ночной плейлист", tracks=sample_tracks)
    original.save_json(export_file)

    restored = Playlist.load_json(export_file)
    assert restored.name == "Ночной плейлист"
    assert restored.tracks == original.tracks


def test_remote_sync_client_success_and_empty(sample_tracks: list[Track]) -> None:
    client = RemoteSyncClient("https://api.songxter.example/", "secret-token")

    empty_playlist = Playlist("Пустой")
    assert client.sync_playlist(empty_playlist) == {"synced": 0, "status": "empty"}

    fake_response = MagicMock()
    fake_response.read.return_value = json.dumps({"synced": 3}).encode("utf-8")
    fake_cm = MagicMock()
    fake_cm.__enter__.return_value = fake_response
    fake_cm.__exit__.return_value = False

    with patch("lab_6.playlist_manager.urlopen", return_value=fake_cm) as mock_urlopen:
        playlist = Playlist("Рабочий", tracks=sample_tracks)
        result = client.sync_playlist(playlist)

    assert result == {"synced": 3, "status": "ok"}
    mock_urlopen.assert_called_once()
    sent_request = mock_urlopen.call_args.args[0]
    assert sent_request.full_url == "https://api.songxter.example/api/v1/playlists/sync"
    assert sent_request.headers["Authorization"] == "Bearer secret-token"


@pytest.mark.parametrize(
    ("side_effect", "expected_exception"),
    [
        (
            HTTPError(
                url="https://api.songxter.example/api/v1/playlists/sync",
                code=503,
                msg="Service Unavailable",
                hdrs=Message(),
                fp=io.BytesIO(b""),
            ),
            RuntimeError,
        ),
        (URLError("connection refused"), ConnectionError),
    ],
)
def test_remote_sync_client_handles_errors(
    sample_tracks: list[Track],
    side_effect: Exception,
    expected_exception: type[Exception],
) -> None:
    client = RemoteSyncClient("https://api.songxter.example", "token")
    playlist = Playlist("Тест ошибок", tracks=sample_tracks)

    with (
        patch("lab_6.playlist_manager.urlopen", side_effect=side_effect),
        pytest.raises(expected_exception),
    ):
        client.sync_playlist(playlist)

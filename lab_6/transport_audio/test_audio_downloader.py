import os
import requests
import pytest
from unittest.mock import MagicMock
from bs4 import BeautifulSoup
import tri
from tri import AudioDownloader


@pytest.fixture
def dl(tmp_path):
    return AudioDownloader(str(tmp_path))


def _fake_resp(chunks):
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.iter_content = MagicMock(return_value=iter(chunks))
    return resp


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Car Horn", "Car_Horn"),
        ('a/b:c*d?e"f<g>h|i', "abcdefghi"),
        ("  spaced   name  ", "spaced_name"),
        ("", "sound"),
        ("!!!", "sound"),
        ("---", "sound"),
        ("a.b.c", "abc"),
        ("Привет Мир", "Привет_Мир"),
        ("x" * 80, "x" * 50),
    ],
)
def test_create_safe_filename(dl, raw, expected):
    assert dl._create_safe_filename(raw) == expected


def test_extract_audio_absolute_url_and_title(dl):
    html = '<div class="item-title">Car Horn</div><audio><source src="https://cdn.mixkit.co/horn.mp3"></audio>'
    soup = BeautifulSoup(html, "html.parser")
    track = dl._extract_track_from_audio(soup.find("audio"))
    assert track["url"] == "https://cdn.mixkit.co/horn.mp3"
    assert track["title"] == "Car Horn"


def test_extract_audio_relative_url_and_fallback_title(dl):
    soup = BeautifulSoup('<audio><source src="/media/horn.mp3"></audio>', "html.parser")
    track = dl._extract_track_from_audio(soup.find("audio"))
    assert track["url"] == "https://mixkit.co/media/horn.mp3"
    assert track["title"] == "transport_sound"


def test_extract_audio_no_source_returns_none(dl):
    soup = BeautifulSoup("<audio></audio>", "html.parser")
    assert dl._extract_track_from_audio(soup.find("audio")) is None


def test_extract_audio_exception_returns_none(dl):
    assert dl._extract_track_from_audio(None) is None


def test_extract_player_url_and_title(dl):
    html = '<h3 class="track-title">Siren</h3><div data-audio-player-preview-url-value="https://cdn.mixkit.co/siren.mp3"></div>'
    soup = BeautifulSoup(html, "html.parser")
    track = dl._extract_track_from_player(soup.find("div"))
    assert track["url"] == "https://cdn.mixkit.co/siren.mp3"
    assert track["title"] == "Siren"


def test_extract_player_empty_url_returns_none(dl):
    soup = BeautifulSoup('<div data-audio-player-preview-url-value=""></div>', "html.parser")
    assert dl._extract_track_from_player(soup.find("div")) is None


def test_extract_player_exception_returns_none(dl):
    assert dl._extract_track_from_player(None) is None


def test_extract_tracks_from_html_combines_sources(dl):
    html = '<audio><source src="https://x/a.mp3"></audio><div data-audio-player-preview-url-value="https://x/b.mp3"></div>'
    soup = BeautifulSoup(html, "html.parser")
    tracks = dl._extract_tracks_from_html(soup)
    assert {t["url"] for t in tracks} == {"https://x/a.mp3", "https://x/b.mp3"}


def test_parse_tracks_success_and_slice(dl, monkeypatch):
    html = '<audio><source src="https://x/a.mp3"></audio><audio><source src="https://x/b.mp3"></audio>'
    resp = MagicMock()
    resp.text = html
    resp.raise_for_status = MagicMock()
    monkeypatch.setattr(dl.session, "get", MagicMock(return_value=resp))
    tracks = dl._parse_tracks_from_url("https://mixkit.co/car/", max_tracks=1)
    assert len(tracks) == 1


def test_parse_tracks_request_exception_returns_empty(dl, monkeypatch):
    monkeypatch.setattr(dl.session, "get", MagicMock(side_effect=requests.RequestException("boom")))
    assert dl._parse_tracks_from_url("u", 5) == []


def test_parse_tracks_generic_exception_returns_empty(dl, monkeypatch):
    resp = MagicMock()
    resp.raise_for_status = MagicMock(side_effect=ValueError("bad"))
    monkeypatch.setattr(dl.session, "get", MagicMock(return_value=resp))
    assert dl._parse_tracks_from_url("u", 5) == []


def test_download_single_track_success(dl, monkeypatch):
    monkeypatch.setattr(dl.session, "get", MagicMock(return_value=_fake_resp([b"x" * 2048])))
    ok = dl._download_single_track({"title": "Horn", "url": "https://x/horn.mp3"}, "car", 1)
    assert ok is True
    assert any(f.endswith(".mp3") for f in os.listdir(dl.download_dir))


def test_download_single_track_too_small_removed(dl, monkeypatch):
    monkeypatch.setattr(dl.session, "get", MagicMock(return_value=_fake_resp([b"x" * 10])))
    ok = dl._download_single_track({"title": "Horn", "url": "https://x/horn.mp3"}, "car", 2)
    assert ok is False
    assert os.listdir(dl.download_dir) == []


def test_download_single_track_already_exists_skips_network(dl, monkeypatch):
    name = dl._create_safe_filename("Horn")
    fname = f"transport_{3:03d}_{name}.mp3"
    with open(os.path.join(dl.download_dir, fname), "wb") as f:
        f.write(b"x")
    getmock = MagicMock()
    monkeypatch.setattr(dl.session, "get", getmock)
    ok = dl._download_single_track({"title": "Horn", "url": "https://x/horn.mp3"}, "car", 3)
    assert ok is True
    getmock.assert_not_called()


def test_download_single_track_network_error(dl, monkeypatch):
    monkeypatch.setattr(dl.session, "get", MagicMock(side_effect=Exception("net")))
    ok = dl._download_single_track({"title": "Horn", "url": "https://x/horn.mp3"}, "car", 4)
    assert ok is False


def test_download_transport_audio_respects_count(dl, monkeypatch):
    monkeypatch.setattr(tri.time, "sleep", lambda *a, **k: None)
    tracks = [{"title": "t1", "url": "u1"}, {"title": "t2", "url": "u2"}]
    monkeypatch.setattr(dl, "_parse_tracks_from_url", MagicMock(return_value=tracks))
    dmock = MagicMock(return_value=True)
    monkeypatch.setattr(dl, "_download_single_track", dmock)
    total = dl.download_transport_audio(3)
    assert total == 3
    assert dmock.call_count == 3


def test_download_transport_audio_no_tracks(dl, monkeypatch):
    monkeypatch.setattr(tri.time, "sleep", lambda *a, **k: None)
    monkeypatch.setattr(dl, "_parse_tracks_from_url", MagicMock(return_value=[]))
    assert dl.download_transport_audio(5) == 0


def test_download_transport_audio_category_exception(dl, monkeypatch):
    monkeypatch.setattr(tri.time, "sleep", lambda *a, **k: None)
    monkeypatch.setattr(dl, "_parse_tracks_from_url", MagicMock(side_effect=Exception("cat")))
    assert dl.download_transport_audio(5) == 0


def test_get_downloaded_files_info_filters_mp3(dl, monkeypatch):
    monkeypatch.chdir(dl.download_dir)
    with open(os.path.join(dl.download_dir, "a.mp3"), "wb") as f:
        f.write(b"x")
    with open(os.path.join(dl.download_dir, "b.txt"), "w") as f:
        f.write("x")
    info = dl.get_downloaded_files_info()
    assert len(info) == 1
    assert info[0]["filename"] == "a.mp3"
    assert "absolute_path" in info[0] and "relative_path" in info[0]


def test_get_downloaded_files_info_error_returns_empty(dl, monkeypatch):
    monkeypatch.setattr(tri.os, "listdir", MagicMock(side_effect=OSError("x")))
    assert dl.get_downloaded_files_info() == []
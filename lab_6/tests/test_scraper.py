import csv
import os
import pytest
import requests
import scraper


class FakeResponse:
    """Стаб HTTP-ответа requests.Response."""

    def __init__(self, status_code=200, text="", url="", chunks=None):
        self.status_code = status_code
        self.text = text
        self.url = url
        self._chunks = chunks or []

    def iter_content(self, chunk_size=8192):
        yield from self._chunks


def test_create_directory_creates_and_is_idempotent(tmp_path):
    target_dir = tmp_path / "nested" / "dataset"

    scraper.create_directory(str(target_dir))
    assert target_dir.is_dir()
    scraper.create_directory(str(target_dir))
    assert target_dir.is_dir()


def test_create_directory_handles_os_error(monkeypatch, capsys):
    monkeypatch.setattr(os.path, "exists", lambda _: False)

    def raise_os_error(_):
        raise OSError("Permission denied")

    monkeypatch.setattr(os, "makedirs", raise_os_error)

    scraper.create_directory("/forbidden/dir")
    assert "Ошибка при создании директории" in capsys.readouterr().out


def test_save_annotation_writes_csv(tmp_path, capsys):
    csv_path = tmp_path / "annotation.csv"
    rows = [
        ("/abs/track_1.mp3", "dataset/track_1.mp3"),
        ("/abs/track_2.mp3", "dataset/track_2.mp3"),
    ]

    scraper.save_annotation(rows, str(csv_path))

    with open(csv_path, mode="r", encoding="utf-8") as f:
        saved = list(csv.reader(f))

    assert saved == [
        ["Absolute Path", "Relative Path"],
        ["/abs/track_1.mp3", "dataset/track_1.mp3"],
        ["/abs/track_2.mp3", "dataset/track_2.mp3"],
    ]
    assert "Аннотация успешно сохранена" in capsys.readouterr().out


def test_save_annotation_handles_io_error(monkeypatch, capsys):
    def raise_io_error(*args, **kwargs):
        raise IOError("Disk full")

    monkeypatch.setattr(scraper, "open", raise_io_error, raising=False)

    scraper.save_annotation([("/abs/1.mp3", "1.mp3")], "annotation.csv")
    assert "Ошибка при записи аннотации" in capsys.readouterr().out


def test_download_file_success(tmp_path, monkeypatch):
    def fake_get(url, timeout):
        assert url == "https://cdn.example.com/track.mp3"
        assert timeout == 15
        return FakeResponse(chunks=[b"ID3", b"\x01\x02\x03"])

    monkeypatch.setattr(requests, "get", fake_get)

    saved_path = scraper.download_file(
        "https://cdn.example.com/track.mp3",
        str(tmp_path),
        "track_1.mp3",
    )

    expected_path = os.path.join(str(tmp_path), "track_1.mp3")
    assert saved_path == expected_path
    assert (tmp_path / "track_1.mp3").read_bytes() == b"ID3\x01\x02\x03"


@pytest.mark.parametrize(
    "exc",
    [
        requests.exceptions.Timeout("Request timed out"),
        requests.exceptions.ConnectionError("Connection refused"),
        requests.exceptions.HTTPError("500 Server Error"),
    ],
)
def test_download_file_handles_network_errors(tmp_path, monkeypatch, capsys, exc):
    def fake_get(url, timeout):
        raise exc

    monkeypatch.setattr(requests, "get", fake_get)

    result = scraper.download_file("https://cdn.example.com/1.mp3", str(tmp_path), "track_1.mp3")

    assert result is None
    assert "Ошибка сети при скачивании" in capsys.readouterr().out


def test_download_file_handles_io_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(requests, "get", lambda url, timeout: FakeResponse(chunks=[b"data"]))
    non_existent_folder = tmp_path / "missing_folder"

    result = scraper.download_file(
        "https://cdn.example.com/1.mp3",
        str(non_existent_folder),
        "track_1.mp3",
    )

    assert result is None
    assert "Ошибка записи файла" in capsys.readouterr().out


@pytest.mark.parametrize(
    "limit, expected_pages, expected_urls",
    [
        (1, 1, ["https://cdn.mixkit.co/1.mp3"]),
        (2, 1, ["https://cdn.mixkit.co/1.mp3", "https://cdn.mixkit.co/2.mp3"]),
        (3, 2, ["https://cdn.mixkit.co/1.mp3", "https://cdn.mixkit.co/2.mp3", "https://cdn.mixkit.co/3.mp3"]),
    ],
)
def test_scrape_mixkit_audio_pagination_and_limit(
    tmp_path, monkeypatch, limit, expected_pages, expected_urls
):
    monkeypatch.chdir(tmp_path)

    page_1_html = """
    <html><body>
        <div data-test-id="audio-player" data-audio-player-preview-url-value="https://cdn.mixkit.co/1.mp3"></div>
        <div data-test-id="audio-player"></div>
        <div data-test-id="audio-player" data-audio-player-preview-url-value="https://cdn.mixkit.co/2.mp3"></div>
    </body></html>
    """
    page_2_html = """
    <html><body>
        <div data-test-id="audio-player" data-audio-player-preview-url-value="https://cdn.mixkit.co/3.mp3"></div>
        <div data-test-id="audio-player" data-audio-player-preview-url-value="https://cdn.mixkit.co/4.mp3"></div>
    </body></html>
    """

    requested_pages = []
    downloaded_calls = []

    def fake_get(url, headers, timeout):
        requested_pages.append(url)
        html = page_1_html if url.endswith("?page=1") else page_2_html
        return FakeResponse(status_code=200, text=html, url=url)

    def fake_download(audio_url, save_dir, filename):
        downloaded_calls.append((audio_url, filename))
        return os.path.join(save_dir, filename)

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(scraper, "download_file", fake_download)

    result = scraper.scrape_mixkit_audio(limit=limit, save_dir="dataset")

    assert len(requested_pages) == expected_pages
    assert len(result) == limit
    assert [call[0] for call in downloaded_calls] == expected_urls
    assert [call[1] for call in downloaded_calls] == [f"track_{i}.mp3" for i in range(1, limit + 1)]
    for abs_path, rel_path in result:
        assert os.path.isabs(abs_path)
        assert not os.path.isabs(rel_path)


def test_scrape_mixkit_audio_skips_failed_download(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    html = """
    <div data-test-id="audio-player" data-audio-player-preview-url-value="https://cdn.mixkit.co/bad.mp3"></div>
    <div data-test-id="audio-player" data-audio-player-preview-url-value="https://cdn.mixkit.co/good.mp3"></div>
    """

    monkeypatch.setattr(
        requests,
        "get",
        lambda url, headers, timeout: FakeResponse(status_code=200, text=html, url=url),
    )

    def fake_download(audio_url, save_dir, filename):
        if "bad.mp3" in audio_url:
            return None
        return os.path.join(save_dir, filename)

    monkeypatch.setattr(scraper, "download_file", fake_download)

    result = scraper.scrape_mixkit_audio(limit=1, save_dir="dataset")

    assert len(result) == 1
    assert result[0][1].endswith("track_1.mp3")


def test_scrape_mixkit_audio_stops_on_non_200_status(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        requests,
        "get",
        lambda url, headers, timeout: FakeResponse(status_code=404, url=url),
    )

    result = scraper.scrape_mixkit_audio(limit=3, save_dir="dataset")

    assert result == []
    assert "Страница недоступна" in capsys.readouterr().out


def test_scrape_mixkit_audio_stops_on_redirect_to_base_url(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    base_url = "https://mixkit.co/free-stock-music/instrument/piano/"
    page_1_html = (
        '<div data-test-id="audio-player" '
        'data-audio-player-preview-url-value="https://cdn.mixkit.co/1.mp3"></div>'
    )

    def fake_get(url, headers, timeout):
        if url.endswith("?page=1"):
            return FakeResponse(status_code=200, text=page_1_html, url=url)
        return FakeResponse(status_code=200, text=page_1_html, url=base_url)

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(
        scraper,
        "download_file",
        lambda audio_url, save_dir, filename: os.path.join(save_dir, filename),
    )

    result = scraper.scrape_mixkit_audio(limit=5, save_dir="dataset")

    assert len(result) == 1
    assert "перенаправлению на базовый URL" in capsys.readouterr().out


def test_scrape_mixkit_audio_handles_unexpected_exception(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def raise_runtime_error(*args, **kwargs):
        raise RuntimeError("Unexpected failure")

    monkeypatch.setattr(requests, "get", raise_runtime_error)

    result = scraper.scrape_mixkit_audio(limit=2, save_dir="dataset")

    assert result == []
    assert "Критическая ошибка при парсинге" in capsys.readouterr().out

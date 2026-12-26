"""Небольшой, разложенный на понятные части конвейер музыкального загрузчика."""

from __future__ import annotations

import csv
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

from bs4 import BeautifulSoup

MP3_SUFFIX = ".mp3"
ALLOWED_HOSTS = {"mixkit.co", "assets.mixkit.co"}
SAFE_CHARS = re.compile(r"[^\w.-]+", re.UNICODE)
DURATION_SECONDS = re.compile(r"(?:^|[_-])(\d+)[_-]?sec(?:[_-]|$)", re.IGNORECASE)
DURATION_MINUTES = re.compile(
    r"(?:^|[_-])(\d+)[_-]?min[_-]?(\d+)(?:[_-]|$)", re.IGNORECASE
)


@dataclass(frozen=True, slots=True)
class TrackAnnotation:
    genre: str
    url: str
    filename: str
    duration: str


def safe_filename(genre: str, url: str, index: int) -> str:
    """Собирает короткое имя файла из жанра и имени, взятого из URL."""
    source_name = unquote(Path(urlparse(url).path).name) or "track.mp3"
    stem, suffix = Path(source_name).stem, Path(source_name).suffix or MP3_SUFFIX
    safe_genre = SAFE_CHARS.sub("_", genre).strip("._") or "music"
    safe_stem = SAFE_CHARS.sub("_", stem).strip("._") or "track"
    return f"{safe_genre}_{index:03d}_{safe_stem[:100]}{suffix.lower()}"


def duration_from_url(url: str) -> str:
    """Читает длительность из имени файла; неизвестное значение отмечает явно."""
    name = Path(urlparse(url).path).stem
    seconds_match = DURATION_SECONDS.search(name)
    if seconds_match:
        seconds = int(seconds_match.group(1))
        return f"{seconds // 60}:{seconds % 60:02d}"
    minutes_match = DURATION_MINUTES.search(name)
    if minutes_match:
        return f"{int(minutes_match.group(1))}:{int(minutes_match.group(2)):02d}"
    return "unknown"


def _is_allowed_mp3(url: str) -> bool:
    parsed = urlparse(url)
    return (
        parsed.scheme == "https"
        and parsed.hostname in ALLOWED_HOSTS
        and parsed.path.lower().endswith(MP3_SUFFIX)
    )


def extract_mp3_urls(html: str, page_url: str) -> list[str]:
    """Находит ссылки в audio и anchor тегах, проверяя конечный домен."""
    soup = BeautifulSoup(html, "html.parser")
    candidates: list[str] = []
    for tag in soup.find_all(["audio", "a"]):
        raw_url = tag.get("src") if tag.name == "audio" else tag.get("href")
        if isinstance(raw_url, str) and raw_url:
            candidates.append(urljoin(page_url, raw_url))

    return list(dict.fromkeys(url for url in candidates if _is_allowed_mp3(url)))


class PageCollector:
    """Собирает уникальные ссылки, оставляя получение страниц внешней зависимостью."""

    def __init__(self, fetch_page: Callable[[str], str]) -> None:
        self._fetch_page = fetch_page

    def collect(self, page_urls: Iterable[str]) -> list[str]:
        found: dict[str, None] = {}
        for page_url in page_urls:
            html = self._fetch_page(page_url)
            for track_url in extract_mp3_urls(html, page_url):
                found.setdefault(track_url, None)
        return list(found)


class AnnotationStore:
    """Единственное место, отвечающее за формат и запись CSV-аннотаций."""

    FIELDS = ("genre", "url", "filename", "duration")

    def __init__(self, path: Path) -> None:
        self.path = path

    def append(self, tracks: Iterable[TrackAnnotation]) -> int:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_header = not self.path.exists() or self.path.stat().st_size == 0
        count = 0
        with self.path.open("a", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=self.FIELDS)
            if needs_header:
                writer.writeheader()
            for track in tracks:
                writer.writerow({field: getattr(track, field) for field in self.FIELDS})
                count += 1
        return count


def make_annotations(genre: str, urls: Iterable[str]) -> Iterator[TrackAnnotation]:
    """Преобразует найденные ссылки в записи каталога без файлового I/O."""
    for index, url in enumerate(urls, start=1):
        yield TrackAnnotation(
            genre=genre,
            url=url,
            filename=safe_filename(genre, url, index),
            duration=duration_from_url(url),
        )

"""Функции каталога и небольшой HTTP-клиент для музыкальных треков."""

from __future__ import annotations

import csv
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from io import TextIOBase
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

_SAFE_PART = re.compile(r"[^\w.-]+", re.UNICODE)


@dataclass(frozen=True, slots=True)
class Track:
    genre: str
    url: str
    filename: str


def parse_duration(value: str) -> int:
    """Преобразует секунды, M:SS или H:MM:SS в секунды без догадок."""
    parts = value.strip().split(":")
    try:
        numbers = [int(part) for part in parts]
    except ValueError as error:
        raise ValueError(f"Некорректная длительность: {value!r}") from error
    if not numbers or any(number < 0 for number in numbers):
        raise ValueError(f"Некорректная длительность: {value!r}")
    if len(numbers) == 1:
        return numbers[0]
    if len(numbers) == 2 and numbers[1] < 60:
        return numbers[0] * 60 + numbers[1]
    if len(numbers) == 3 and numbers[1] < 60 and numbers[2] < 60:
        return numbers[0] * 3600 + numbers[1] * 60 + numbers[2]
    raise ValueError(f"Некорректная длительность: {value!r}")


def make_filename(genre: str, url: str, index: int) -> str:
    """Создаёт безопасное имя из жанра и последнего сегмента URL."""
    if index < 1:
        raise ValueError("index должен быть положительным")
    original = unquote(Path(urlparse(url).path).name)
    stem, suffix = Path(original).stem, Path(original).suffix
    safe_genre = _SAFE_PART.sub("_", genre).strip("._") or "music"
    safe_stem = _SAFE_PART.sub("_", stem).strip("._") or "track"
    safe_suffix = suffix.lower() if suffix.lower() == ".mp3" else ".mp3"
    return f"{safe_genre}_{index:03d}_{safe_stem[:100]}{safe_suffix}"


def extract_mp3_urls(html: str, page_url: str) -> list[str]:
    """Извлекает уникальные HTTPS MP3 URL с разрешённых доменов."""
    soup = BeautifulSoup(html, "html.parser")
    found: dict[str, None] = {}
    for tag in soup.find_all(["audio", "a"]):
        attribute = "src" if tag.name == "audio" else "href"
        raw_url = tag.get(attribute)
        if not isinstance(raw_url, str) or not raw_url:
            continue
        candidate = urljoin(page_url, raw_url)
        parsed = urlparse(candidate)
        if (
            parsed.scheme == "https"
            and parsed.hostname in {"mixkit.co", "assets.mixkit.co"}
            and parsed.path.lower().endswith(".mp3")
        ):
            found.setdefault(candidate, None)
    return list(found)


def read_catalog(source: TextIOBase) -> list[Track]:
    """Читает CSV с колонками genre,url,filename и валидирует обязательные поля."""
    reader = csv.DictReader(source)
    required = {"genre", "url", "filename"}
    if reader.fieldnames is None or not required.issubset(reader.fieldnames):
        raise ValueError(f"CSV должен содержать колонки: {', '.join(sorted(required))}")
    tracks = []
    for line, row in enumerate(reader, start=2):
        values = [row.get(field, "").strip() for field in ("genre", "url", "filename")]
        if not all(values):
            raise ValueError(f"Пустое обязательное поле в строке {line}")
        tracks.append(Track(*values))
    return tracks


class MusicDownloader:
    """Клиент с внедряемой сессией, чтобы сеть можно было заменить в тестах."""

    def __init__(self, session: requests.Session, attempts: int = 2) -> None:
        if attempts < 1:
            raise ValueError("attempts должен быть не меньше 1")
        self.session = session
        self.attempts = attempts

    def fetch_html(self, url: str) -> str | None:
        with self.session.get(url, timeout=10) as response:
            response.raise_for_status()
            if "text/html" not in response.headers.get("Content-Type", ""):
                return None
            return response.text

    def download_file(self, url: str, destination: Path) -> bool:
        """Пишет тело во временный файл и публикует его после завершения ответа."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.part")
        for _attempt in range(self.attempts):
            try:
                with self.session.get(url, timeout=20, stream=True) as response:
                    response.raise_for_status()
                    with temporary.open("wb") as output:
                        for chunk in response.iter_content(chunk_size=8192):
                            if chunk:
                                output.write(chunk)
                if temporary.stat().st_size == 0:
                    raise ValueError("сервер вернул пустой файл")
                os.replace(temporary, destination)
                return True
            except (requests.RequestException, OSError, ValueError):
                temporary.unlink(missing_ok=True)
        return False


def annotation_rows(tracks: Iterable[Track]) -> list[dict[str, str]]:
    """Подготавливает записи для CSV writer, сохраняя объявленный порядок полей."""
    return [
        {"genre": track.genre, "url": track.url, "filename": track.filename}
        for track in tracks
    ]

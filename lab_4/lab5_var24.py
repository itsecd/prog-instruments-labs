import argparse
import csv
import json
import logging
import os
import random
import re
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://mixkit.co/free-stock-music"
MP3_URL_PATTERN = re.compile(r'^https://assets\.mixkit\.co/[^\s"]+\.mp3$')
DEFAULT_HEADERS = {"User-Agent": "Mozilla/5.0"}
HTML_TIMEOUT = 15
DOWNLOAD_TIMEOUT = (5, 30)
CHUNK_SIZE = 8192
CSV_HEADERS = ("genre", "abs_path", "rel_path", "url")
DEFAULT_GENRES = ("country", "funk", "classical")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrackRecord:
    """Метаданные скачанного музыкального трека."""

    genre: str
    abs_path: Path
    rel_path: Path
    url: str

    def to_csv_row(self) -> list[str]:
        return [self.genre, str(self.abs_path), str(self.rel_path), self.url]


class FileIterator:
    """Итератор по MP3-файлам с поддержкой перехода к предыдущему треку."""

    def __init__(self, paths: Iterable[str | Path]) -> None:
        self._files: list[Path] = [
            Path(p) for p in paths if str(p).lower().endswith(".mp3")
        ]
        self._index = 0

    @classmethod
    def from_directory(cls, directory: str | Path) -> "FileIterator":
        dir_path = Path(directory).resolve()
        return cls(sorted(dir_path.iterdir()))

    @classmethod
    def from_csv(cls, csv_path: str | Path) -> "FileIterator":
        tracks: list[Path] = []
        with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                track_path = row.get("abs_path")
                if track_path and track_path.strip():
                    tracks.append(Path(track_path.strip()))
        return cls(tracks)

    def __iter__(self) -> Iterator[str]:
        return self

    def __next__(self) -> str:
        if self._index >= len(self._files):
            raise StopIteration
        file_path = self._files[self._index]
        self._index += 1
        return str(file_path)

    def prev(self) -> str:
        if not self._files:
            raise StopIteration
        self._index = (self._index - 2) % len(self._files)
        return next(self)


def parse_args() -> argparse.Namespace:
    """Парсинг аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Скачивание треков с Mixkit и формирование CSV-датасета."
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Папка для сохранения всех треков",
    )
    parser.add_argument(
        "--csv_path",
        type=Path,
        required=True,
        help="Путь к выходному CSV-файлу",
    )
    parser.add_argument(
        "--genres",
        nargs="+",
        default=list(DEFAULT_GENRES),
        help="Список жанров для скачивания",
    )
    return parser.parse_args()


def init_csv(csv_path: Path) -> None:
    """Создаёт CSV-файл с заголовком."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_HEADERS)


def append_to_csv(csv_path: Path, records: Iterable[TrackRecord]) -> None:
    """Добавляет набор записей в CSV-файл за одно открытие файла."""
    rows = [record.to_csv_row() for record in records]
    if not rows:
        return
    with csv_path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerows(rows)


def build_genre_url(genre: str) -> str:
    """Создаёт ссылку на страницу жанра в Mixkit."""
    return f"{BASE_URL}/{genre}/"


def fetch_html(session: requests.Session, url: str) -> str:
    """Получает HTML-код страницы."""
    response = session.get(url, timeout=HTML_TIMEOUT)
    response.raise_for_status()
    return response.text


def _collect_mp3_urls(node: Any, collected: list[str]) -> None:
    """Рекурсивно обходит JSON-структуру и собирает ссылки на MP3."""
    if isinstance(node, dict):
        for value in node.values():
            _collect_mp3_urls(value, collected)
    elif isinstance(node, list):
        for item in node:
            _collect_mp3_urls(item, collected)
    elif isinstance(node, str) and MP3_URL_PATTERN.match(node):
        collected.append(node)


def parse_mp3_urls(html: str) -> list[str]:
    """Парсит JSON-LD скрипты и извлекает уникальные ссылки на MP3."""
    soup = BeautifulSoup(html, "html.parser")
    urls: list[str] = []
    for script in soup.find_all("script", type="application/ld+json"):
        if not script.string:
            continue
        try:
            data = json.loads(script.string)
        except json.JSONDecodeError:
            continue
        _collect_mp3_urls(data, urls)
    return list(dict.fromkeys(urls))


def select_random_urls(urls: list[str]) -> list[str]:
    """Выбирает случайное непустое подмножество ссылок."""
    if not urls:
        return []
    count = random.randint(1, len(urls))
    return random.sample(urls, count)


def download_mp3(session: requests.Session, url: str, target_path: Path) -> None:
    """Скачивает MP3-файл по URL."""
    with session.get(url, timeout=DOWNLOAD_TIMEOUT, stream=True) as response:
        response.raise_for_status()
        with target_path.open("wb") as file:
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                if chunk:
                    file.write(chunk)


def process_genre(
    session: requests.Session,
    genre: str,
    output_dir: Path,
    csv_path: Path,
) -> None:
    """Скачивает случайные треки выбранного жанра и записывает их в CSV."""
    logger.info("Обрабатываем жанр: %s", genre)
    html = fetch_html(session, build_genre_url(genre))

    urls = parse_mp3_urls(html)
    logger.info("Найдено ссылок: %d", len(urls))
    if not urls:
        logger.warning("Ссылки для жанра '%s' не найдены.", genre)
        return

    selected_urls = select_random_urls(urls)
    logger.info("Выбрано для скачивания: %d ссылок", len(selected_urls))

    records: list[TrackRecord] = []
    for url in selected_urls:
        filename = f"{genre}_{Path(url).name}"
        file_path = output_dir / filename

        logger.info("Скачиваем: %s", url)
        download_mp3(session, url, file_path)

        records.append(
            TrackRecord(
                genre=genre,
                abs_path=file_path.resolve(),
                rel_path=Path(os.path.relpath(file_path)),
                url=url,
            )
        )

    append_to_csv(csv_path, records)


def main() -> None:
    """Точка входа программы."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    args = parse_args()

    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        init_csv(args.csv_path)

        with requests.Session() as session:
            session.headers.update(DEFAULT_HEADERS)
            for genre in args.genres:
                process_genre(session, genre, args.output_dir, args.csv_path)
    except (requests.RequestException, OSError) as exc:
        logger.error("Ошибка при выполнении программы: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()

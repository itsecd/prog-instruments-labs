import argparse
import csv
import json
import os
import random
import re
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
    """
    Парсинг командной строки
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', help='Папка для сохранения всех треков')
    parser.add_argument('--csv_path', help='Путь к выходному CSV-файлу')
    return parser.parse_args()


def init_csv(csv_path: str | Path) -> None:
    """Создаёт CSV-файл с заголовком."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_HEADERS)


def append_to_csv(csv_path: str | Path, records: Iterable[TrackRecord]) -> None:
    """Добавляет набор записей в CSV-файл за одно открытие файла."""
    rows = [record.to_csv_row() for record in records]
    if not rows:
        return
    with Path(csv_path).open("a", encoding="utf-8", newline="") as file:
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


def download_mp3(session: requests.Session, url: str, target_path: str | Path) -> None:
    """Скачивает MP3-файл по URL."""
    with session.get(url, timeout=DOWNLOAD_TIMEOUT, stream=True) as response:
        response.raise_for_status()
        with Path(target_path).open("wb") as file:
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                if chunk:
                    file.write(chunk)


def process_genre(
    session: requests.Session,
    genre: str,
    output_dir: str,
    csv_path: str,
) -> None:
    """
    Обрабатывает один жанр
    """
    print(f"Обрабатываем жанр: {genre}")
    html = fetch_html(session, build_genre_url(genre))

    urls: list[str] = parse_mp3_urls(html)
    print(f"Найдено ссылок: {len(urls)}")
    if not urls:
        print("Ссылки не найдены!")
        return

    selected_urls: list[str] = select_random_urls(urls)
    print(f"Выбрано для скачивания: {len(selected_urls)} ссылок")

    csv_data: list[TrackRecord] = []

    for url in selected_urls:
        filename = f"{genre}_{os.path.basename(url)}"
        print(f"Скачиваем: {url}")
        download_mp3(session, url, os.path.join(output_dir, filename))

    abs_path_iterator = FileIterator.from_directory(output_dir)

    for abs_path in abs_path_iterator:
        rel_path = os.path.join(output_dir, f"{genre}_{os.path.basename(url)}")
        csv_data.append(
            TrackRecord(
                genre=genre,
                abs_path=Path(abs_path),
                rel_path=Path(rel_path),
                url=url,
            )
        )

    append_to_csv(csv_path, csv_data)


def main() -> None:
    """
    Основная функция программы
    """
    try:
        args = parse_args()
        init_csv(args.csv_path)
        os.makedirs(args.output_dir, exist_ok=True)

        with requests.Session() as session:
            session.headers.update(DEFAULT_HEADERS)
            for genre in DEFAULT_GENRES:
                process_genre(session, genre, args.output_dir, args.csv_path)

    except Exception as e:
        print(f"Ошибка при выполнении программы: {e}")


if __name__ == '__main__':
    main()

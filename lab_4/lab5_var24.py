import argparse
import csv
import json
import os
import random
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://mixkit.co/free-stock-music"
MP3_URL_PATTERN = re.compile(r'https://assets\.mixkit\.co/[^\s"]+\.mp3')
DEFAULT_HEADERS = {"User-Agent": "Mozilla/5.0"}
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


def csv_init(csv_path: str) -> None:
    """
    Создаёт CSV-файл с заголовком
    """
    with open(csv_path, 'w', encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_HEADERS)


def append_to_csv(csv_path: str, csv_data: Iterable[TrackRecord]) -> None:
    """
    Добавляет строки в CSV-файл
    """
    for record in csv_data:
        with open(csv_path, 'a', encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(record.to_csv_row())


def generate_url(genre: str) -> str:
    """
    Создаёт ссылку на страницу жанра в Mixkit
    """
    return f"{BASE_URL}/{genre}/"


def get_html(url: str) -> str:
    """
    Получает HTML страницы
    """
    resp = requests.get(url, headers=DEFAULT_HEADERS)
    resp.raise_for_status()
    return resp.text


def mp3_parse(html: str) -> list[str]:
    """
    Парсит JSON-LD скрипты и извлекает ссылки
    """
    soup = BeautifulSoup(html, 'html.parser')
    urls: list[str] = []
    for script in soup.find_all('script', type='application/ld+json'):
        try:
            data = json.loads(script.string or '')
        except json.JSONDecodeError:
            continue
        js = json.dumps(data)
        found = MP3_URL_PATTERN.findall(js)
        urls.extend(found)
    return list(dict.fromkeys(urls))


def random_urls(urls: list[str]) -> list[str]:
    """
    Выбирает случайное непустое подмножество ссылок
    """
    if not urls:
        return []
    n = random.randint(1, len(urls))
    return random.sample(urls, n)


def download_mp3(url: str, path: str) -> None:
    """
    Скачивает MP3-файл по URL
    """
    try:
        resp = requests.get(url, timeout=DOWNLOAD_TIMEOUT, stream=True)
        resp.raise_for_status()
        with open(path, 'wb') as f:
            for chunk in resp.iter_content(CHUNK_SIZE):
                if chunk:
                    f.write(chunk)
    except Exception:
        raise


def process_genre(genre: str, output_dir: str, csv_path: str) -> None:
    """
    Обрабатывает один жанр
    """
    print(f"Обрабатываем жанр: {genre}")
    html = get_html(generate_url(genre))

    urls: list[str] = mp3_parse(html)
    print(f"Найдено ссылок: {len(urls)}")
    if not urls:
        print("Ссылки не найдены!")
        return

    selected_urls: list[str] = random_urls(urls)
    print(f"Выбрано для скачивания: {len(selected_urls)} ссылок")

    csv_data: list[TrackRecord] = []

    for url in selected_urls:
        filename = f"{genre}_{os.path.basename(url)}"
        print(f"Скачиваем: {url}")
        download_mp3(url, os.path.join(output_dir, filename))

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
        csv_init(args.csv_path)
        os.makedirs(args.output_dir, exist_ok=True)

        for genre in DEFAULT_GENRES:
            process_genre(genre, args.output_dir, args.csv_path)

    except Exception as e:
        print(f"Ошибка при выполнении программы: {e}")


if __name__ == '__main__':
    main()

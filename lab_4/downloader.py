"""Основной класс для загрузки музыки."""

import csv
import os
import random
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import unquote, urlparse

import requests

from config import CSV_HEADERS, DEFAULT_CONFIG, GENRES
from music_pipeline import extract_mp3_urls, is_allowed_mp3
from utils import (
    create_safe_filename,
    distribute_files_by_genre,
    generate_url,
    get_duration_from_url,
    random_urls,
)


class MusicDownloader:
    """Класс для скачивания музыки с сайта Mixkit."""

    def __init__(self, config: dict | None = None):
        """
        Инициализация загрузчика.

        Args:
            config: Конфигурация загрузчика
        """
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": self.config["user_agent"]})

    def get_html(self, url: str) -> str | None:
        """Возвращает только HTML-страницы, закрывая ответ при любом исходе."""
        try:
            with self.session.get(
                url, timeout=self.config["request_timeout"]
            ) as response:
                response.raise_for_status()
                if "text/html" in response.headers.get("Content-Type", ""):
                    return response.text
        except requests.RequestException as error:
            print(f"Ошибка загрузки страницы {url}: {error}")
        return None

    def parse_mp3_urls(self, html: str) -> list[str]:
        """Извлекает уникальные ссылки на треки Mixkit."""
        return extract_mp3_urls(html or "", "https://mixkit.co/")

    def _save_response(self, response: requests.Response, target: Path) -> bool:
        """Публикует файл только после получения полного ответа."""
        length = response.headers.get("Content-Length")
        expected = (
            int(length)
            if length
            and length.isdecimal()
            and not response.headers.get("Content-Encoding")
            else None
        )
        if expected is not None and expected <= 1024:
            return False

        partial = None
        try:
            with NamedTemporaryFile(
                dir=target.parent, suffix=".part", delete=False
            ) as temp:
                partial = Path(temp.name)
                for chunk in response.iter_content(chunk_size=8192):
                    temp.write(chunk)
                size = temp.tell()

            if size <= 1024 or (expected is not None and size != expected):
                return False
            partial.replace(target)
            return True
        finally:
            if partial is not None:
                partial.unlink(missing_ok=True)

    def download_mp3(self, url: str, path: str) -> bool:
        """Повторяет запрос при временных ошибках сети."""
        if not is_allowed_mp3(url):
            return False
        for attempt in range(self.config["retry_attempts"]):
            if attempt:
                time.sleep(random.uniform(1, 3))
            try:
                with self.session.get(
                    url,
                    stream=True,
                    timeout=self.config["download_timeout"],
                    allow_redirects=False,
                ) as response:
                    response.raise_for_status()
                    if response.status_code != 200:
                        return False
                    if self._save_response(response, Path(path)):
                        return True
            except requests.RequestException as error:
                if error.response is not None and error.response.status_code == 404:
                    return False
                print(f"Ошибка загрузки {url}: {error}")
            except OSError as error:
                print(f"Ошибка записи {path}: {error}")
                return False
        return False

    def _collect_urls(self, genre: str) -> list[str]:
        """Обходит страницы жанра, сохраняя порядок первого появления ссылок."""
        urls = []
        for page in range(1, self.config["max_pages"] + 1):
            if page > 1:
                time.sleep(
                    random.uniform(self.config["min_delay"], self.config["max_delay"])
                )
            html = self.get_html(generate_url(genre, page))
            if html:
                urls.extend(self.parse_mp3_urls(html))
        return list(dict.fromkeys(urls))

    def _download_track(
        self, genre: str, url: str, index: int, folder: Path
    ) -> list[str] | None:
        """Формирует строку исходного каталога только для нового файла."""
        base_name = unquote(Path(urlparse(url).path).name)
        filename = create_safe_filename(base_name, genre, index)
        path = folder / filename
        if path.exists() or not self.download_mp3(url, str(path)):
            return None

        return [
            genre,
            str(path.resolve()),
            filename,
            url,
            filename,
            get_duration_from_url(url),
        ]

    def process_genre(
        self, genre: str, output_dir: str, csv_path: str, min_files: int, max_files: int
    ) -> int:
        """Выбирает треки жанра и возвращает число новых записей каталога."""
        urls = random_urls(self._collect_urls(genre), min_files, max_files)
        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for index, url in enumerate(urls, 1):
            if index > 1:
                time.sleep(random.uniform(0.5, 1.5))
            row = self._download_track(genre, url, index, folder)
            if row:
                rows.append(row)

        if rows:
            self.append_to_csv(csv_path, rows)
        return len(rows)

    def download_music(
        self, output_dir: str, csv_path: str, min_files: int, max_files: int
    ) -> dict[str, int]:
        """
        Основной метод скачивания музыки.

        Args:
            output_dir: Папка для сохранения
            csv_path: Путь к CSV файлу
            min_files: Минимальное количество файлов
            max_files: Максимальное количество файлов

        Returns:
            Статистика скачивания
        """
        # Создаем директорию
        os.makedirs(output_dir, exist_ok=True)
        print(f"Выходная директория: {output_dir}")

        # Инициализируем CSV
        self.csv_init(csv_path)
        print(f"CSV файл: {csv_path}")

        # Определяем общее количество файлов
        total_to_download = random.randint(min_files, max_files)
        print(f"\nЦель: скачать {total_to_download} файлов")
        print(f"Диапазон: от {min_files} до {max_files} файлов")

        # Распределяем по жанрам
        distribution = distribute_files_by_genre(
            total_to_download,
            GENRES,
            min_per_genre=int(total_to_download >= len(GENRES)),
        )
        print("\nРаспределение файлов по жанрам:")
        for genre, count in distribution.items():
            print(f"  {genre}: {count} файлов")

        total_downloaded = 0
        stats: dict[str, int] = {}

        # Обрабатываем каждый жанр
        for genre in GENRES:
            files_to_download = distribution.get(genre, 0)
            if files_to_download > 0:
                downloaded = self.process_genre(
                    genre=genre,
                    output_dir=output_dir,
                    csv_path=csv_path,
                    min_files=files_to_download,
                    max_files=files_to_download,
                )
                stats[genre] = downloaded
                total_downloaded += downloaded
                print(
                    f"Для жанра {genre} скачано: {downloaded}/{files_to_download} файлов"
                )

        return {
            "total_downloaded": total_downloaded,
            "total_target": total_to_download,
            "by_genre": stats,
        }

    def csv_init(self, csv_path: str) -> None:
        """Сохраняет старые записи и добавляет заголовок только в пустой файл."""
        path = Path(csv_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="") as file:
            if file.tell() == 0:
                csv.writer(file).writerow(CSV_HEADERS)

    def append_to_csv(self, csv_path: str, csv_data: list[list[str]]) -> None:
        """Дописывает строки в каталог с исходными шестью столбцами."""
        self.csv_init(csv_path)
        with open(csv_path, "a", encoding="utf-8", newline="") as file:
            csv.writer(file).writerows(csv_data)

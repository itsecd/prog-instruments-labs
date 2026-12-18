from __future__ import annotations

import os
import sys
from pathlib import Path
from types import TracebackType

import requests
from bs4 import BeautifulSoup

from models import AudioRecord, ScraperConfig
from storage import ensure_directory


class MixkitAudioScraper:
    """Парсер и загрузчик аудиофайлов с сайта Mixkit."""

    def __init__(
        self,
        config: ScraperConfig | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.config = config or ScraperConfig()
        self._owns_session = session is None
        self._session = session or requests.Session()

    def __enter__(self) -> MixkitAudioScraper:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Закрывает HTTP-сессию, если она была создана внутри класса."""
        if self._owns_session:
            self._session.close()

    def fetch_page_html(self, page: int) -> str | None:
        """Загружает HTML указанной страницы. Возвращает None при достижении конца каталога."""
        try:
            response = self._session.get(
                self.config.base_url,
                params={"page": page},
                headers=self.config.headers,
                timeout=self.config.page_timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            print(f"Не удалось загрузить страницу {page}: {exc}", file=sys.stderr)
            return None

        if page > 1 and response.url.rstrip("/") == self.config.base_url.rstrip("/"):
            print(
                f"Страница {page} перенаправила на базовый URL ({self.config.base_url}). "
                "Достигнут конец каталога."
            )
            return None

        return response.text

    def extract_audio_urls(self, html: str) -> list[str]:
        """Извлекает список URL аудиофайлов из HTML-разметки страницы."""
        soup = BeautifulSoup(html, "html.parser")
        items = soup.find_all(
            attrs={self.config.player_attr_name: self.config.player_attr_value}
        )
        urls: list[str] = []
        for item in items:
            audio_url = item.get(self.config.audio_url_attr)
            if isinstance(audio_url, str) and audio_url.strip():
                urls.append(audio_url.strip())
        return urls

    def download_file(self, url: str, target_path: Path) -> bool:
        """Скачивает один аудиофайл по URL в указанный путь."""
        try:
            with self._session.get(
                url,
                headers=self.config.headers,
                timeout=self.config.download_timeout,
                stream=True,
            ) as response:
                response.raise_for_status()
                with target_path.open("wb") as file:
                    for chunk in response.iter_content(chunk_size=self.config.chunk_size):
                        if chunk:
                            file.write(chunk)
            return True
        except requests.RequestException as exc:
            print(f"Ошибка сети при скачивании {target_path.name}: {exc}", file=sys.stderr)
        except OSError as exc:
            print(f"Ошибка записи файла {target_path.name}: {exc}", file=sys.stderr)

        if target_path.exists():
            target_path.unlink(missing_ok=True)
        return False

    def scrape(self, limit: int, save_dir: Path | str) -> list[AudioRecord]:
        """Скачивает до `limit` аудиофайлов в указанную директорию."""
        if limit <= 0:
            raise ValueError("Параметр limit должен быть положительным целым числом.")

        output_dir = ensure_directory(Path(save_dir))
        records: list[AudioRecord] = []
        page = 1

        print(f"Запуск загрузки до {limit} файлов в '{output_dir}'...")

        while len(records) < limit:
            print(f"Обработка страницы {page}...")
            html = self.fetch_page_html(page)
            if html is None:
                break

            audio_urls = self.extract_audio_urls(html)
            if not audio_urls:
                print(f"На странице {page} не найдено аудиофайлов. Остановка.")
                break

            for audio_url in audio_urls:
                if len(records) >= limit:
                    break

                track_index = len(records) + 1
                filename = self.config.filename_template.format(index=track_index)
                target_path = output_dir / filename

                if self.download_file(audio_url, target_path):
                    abs_path = target_path.resolve()
                    rel_path = Path(os.path.relpath(abs_path, start=Path.cwd()))
                    records.append(AudioRecord(absolute_path=abs_path, relative_path=rel_path))
                    print(f"[{track_index}/{limit}] Скачано: {filename}")

            page += 1

        return records
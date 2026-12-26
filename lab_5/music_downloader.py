"""Скачивание каталога треков с диагностическими логами."""

from __future__ import annotations

import argparse
import csv
import logging
import os
import time
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path

import requests

LOGGER = logging.getLogger("music_downloader")


@dataclass(frozen=True, slots=True)
class Track:
    genre: str
    url: str
    filename: str


@dataclass(frozen=True, slots=True)
class DownloadSettings:
    timeout: float = 20
    attempts: int = 3
    minimum_size: int = 1024
    chunk_size: int = 64 * 1024


def configure_logging(output_dir: Path, level: int = logging.INFO) -> None:
    """Настраивает вывод в консоль и в ротируемый файл."""
    output_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"
    )
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    file_handler = RotatingFileHandler(
        output_dir / "downloader.log",
        maxBytes=1_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    LOGGER.handlers.clear()
    LOGGER.setLevel(level)
    LOGGER.addHandler(console)
    LOGGER.addHandler(file_handler)
    LOGGER.propagate = False


def read_catalog(path: Path) -> list[Track]:
    """Загружает строки с жанром, URL и именем файла из CSV."""
    required = {"genre", "url", "filename"}
    with path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"В {path} должны быть колонки: {', '.join(sorted(required))}"
            )
        tracks: list[Track] = []
        for line, row in enumerate(reader, start=2):
            genre, url, filename = (
                row.get(key, "").strip() for key in ("genre", "url", "filename")
            )
            if not all((genre, url, filename)):
                LOGGER.warning(
                    "Пропускаю строку %d: не заполнены обязательные поля", line
                )
                continue
            tracks.append(Track(genre, url, filename))
    LOGGER.info("Прочитано записей каталога: %d из %s", len(tracks), path)
    return tracks


class MusicDownloader:
    """Последовательно скачивает записи, логируя важные этапы и ошибки."""

    def __init__(
        self,
        output_dir: Path,
        session: requests.Session | None = None,
        settings: DownloadSettings = DownloadSettings(),
    ) -> None:
        self.output_dir = output_dir
        self.session = session or requests.Session()
        self.settings = settings

    def _write_response(self, response: requests.Response, target: Path) -> int:
        temp_path = target.with_name(f".{target.name}.part")
        written = 0
        try:
            with temp_path.open("wb") as output:
                for chunk in response.iter_content(chunk_size=self.settings.chunk_size):
                    if chunk:
                        output.write(chunk)
                        written += len(chunk)
            if written < self.settings.minimum_size:
                raise ValueError(f"файл слишком мал: {written} байт")
            os.replace(temp_path, target)
            return written
        finally:
            temp_path.unlink(missing_ok=True)

    def download_track(self, track: Track) -> bool:
        """Скачивает один трек во временный файл и публикует его после проверки."""
        target = self.output_dir / track.genre / track.filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and target.stat().st_size >= self.settings.minimum_size:
            LOGGER.info("Файл уже есть, пропускаю: %s", target)
            return True

        for attempt in range(1, self.settings.attempts + 1):
            LOGGER.info(
                "Скачиваю %s, попытка %d/%d", track.url, attempt, self.settings.attempts
            )
            try:
                with self.session.get(
                    track.url, timeout=self.settings.timeout, stream=True
                ) as response:
                    response.raise_for_status()
                    written = self._write_response(response, target)
                LOGGER.info("Готово: %s (%d байт)", target, written)
                return True
            except requests.exceptions.HTTPError as error:
                status = (
                    error.response.status_code
                    if error.response is not None
                    else "unknown"
                )
                LOGGER.error("HTTP %s при скачивании %s", status, track.url)
                if status == 404:
                    break
            except requests.exceptions.Timeout:
                LOGGER.warning("Таймаут для %s", track.url)
            except requests.exceptions.RequestException:
                LOGGER.exception("Сетевая ошибка для %s", track.url)
            except (OSError, ValueError):
                LOGGER.exception("Не удалось записать %s", target)

            if attempt < self.settings.attempts:
                time.sleep(min(2 ** (attempt - 1), 8))

        LOGGER.error(
            "Не удалось скачать %s после %d попыток", track.url, self.settings.attempts
        )
        return False

    def download_catalog(self, tracks: list[Track]) -> tuple[int, int]:
        LOGGER.info("Начинаю загрузку каталога: %d треков", len(tracks))
        succeeded = 0
        for index, track in enumerate(tracks, start=1):
            succeeded += self.download_track(track)
            LOGGER.info("Прогресс: %d/%d", index, len(tracks))
        failed = len(tracks) - succeeded
        LOGGER.info("Загрузка завершена: успешно %d, ошибок %d", succeeded, failed)
        return succeeded, failed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Загрузчик треков из CSV каталога")
    parser.add_argument("catalog", type=Path, help="CSV с колонками genre,url,filename")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if args.attempts < 1:
        parser.error("--attempts должен быть не меньше 1")
    return args


def main() -> int:
    args = parse_args()
    configure_logging(args.output_dir, logging.DEBUG if args.debug else logging.INFO)
    tracks = read_catalog(args.catalog)
    settings = DownloadSettings(attempts=args.attempts)
    _succeeded, failed = MusicDownloader(
        args.output_dir, settings=settings
    ).download_catalog(tracks)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Асинхронный загрузчик, настройки которого собраны из YAML-профиля."""

from __future__ import annotations

import argparse
import asyncio
import csv
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import aiofiles
import aiohttp
from config import AppConfig, load_config

LOGGER = logging.getLogger("music_downloader")


@dataclass(frozen=True, slots=True)
class Track:
    url: str
    filename: str


def read_catalog(path: Path) -> list[Track]:
    with path.open(encoding="utf-8-sig", newline="") as catalog_file:
        reader = csv.DictReader(catalog_file)
        if reader.fieldnames is None or not {"url", "filename"}.issubset(
            reader.fieldnames
        ):
            raise ValueError("CSV должен содержать колонки url и filename")
        tracks: list[Track] = []
        for line, row in enumerate(reader, start=2):
            url = row.get("url", "").strip()
            filename = Path(row.get("filename", "").strip()).name
            if not url or not filename:
                raise ValueError(f"Пустое поле url или filename, строка {line}")
            tracks.append(Track(url, filename))
        return tracks


async def _download_one(
    track: Track,
    config: AppConfig,
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
) -> bool:
    destination = config.output_dir / Path(track.filename).name
    temporary = destination.with_name(f".{destination.name}.part")
    async with semaphore:
        for attempt in range(1, config.retries + 1):
            try:
                async with session.get(track.url) as response:
                    response.raise_for_status()
                    async with aiofiles.open(temporary, "wb") as output:
                        async for chunk in response.content.iter_chunked(64 * 1024):
                            await output.write(chunk)
                os.replace(temporary, destination)
                LOGGER.info("Скачан %s", destination)
                return True
            except (aiohttp.ClientError, TimeoutError, OSError):
                temporary.unlink(missing_ok=True)
                LOGGER.exception(
                    "Ошибка попытки %d/%d для %s", attempt, config.retries, track.url
                )
                if attempt < config.retries:
                    await asyncio.sleep(min(attempt * 0.2, 1))
    return False


async def download_tracks(config: AppConfig) -> tuple[int, int]:
    tracks = read_catalog(config.catalog)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    timeout = aiohttp.ClientTimeout(total=config.timeout_seconds)
    connector = aiohttp.TCPConnector(limit=config.concurrency)
    semaphore = asyncio.Semaphore(config.concurrency)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        outcomes = await asyncio.gather(
            *(_download_one(track, config, session, semaphore) for track in tracks)
        )
    succeeded = sum(outcomes)
    return succeeded, len(outcomes) - succeeded


def main() -> int:
    parser = argparse.ArgumentParser(description="Загрузчик треков с YAML-профилями")
    parser.add_argument("--profile", choices=("dev", "prod"), default="dev")
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    overrides = {"downloader": {}}
    if args.catalog:
        overrides["downloader"]["catalog"] = str(args.catalog)
    if args.output_dir:
        overrides["downloader"]["output_dir"] = str(args.output_dir)
    config = load_config(args.profile, overrides=overrides)
    logging.basicConfig(
        level=getattr(logging, config.logging_level),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    succeeded, failed = asyncio.run(download_tracks(config))
    LOGGER.info("Завершено: успешно %d, ошибок %d", succeeded, failed)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

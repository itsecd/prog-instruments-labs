"""Асинхронно скачивает музыкальные файлы из CSV-каталога."""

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

LOGGER = logging.getLogger("async_music_downloader")


@dataclass(frozen=True, slots=True)
class Track:
    url: str
    filename: str


@dataclass(frozen=True, slots=True)
class DownloadResult:
    url: str
    path: Path | None
    bytes_written: int
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None


def read_catalog(path: Path) -> list[Track]:
    """Загружает URL и имя файла из CSV с колонками url,filename."""
    with path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None or not {"url", "filename"}.issubset(
            reader.fieldnames
        ):
            raise ValueError("CSV должен содержать колонки url и filename")
        tracks: list[Track] = []
        for line, row in enumerate(reader, start=2):
            url = row.get("url", "").strip()
            filename = Path(row.get("filename", "").strip()).name
            if not url or not filename:
                raise ValueError(f"Пустой URL или filename в строке {line}")
            tracks.append(Track(url, filename))
        return tracks


async def _download_one(
    track: Track,
    output_dir: Path,
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    retries: int,
) -> DownloadResult:
    target = output_dir / Path(track.filename).name
    temporary = target.with_name(f".{target.name}.part")
    async with semaphore:
        for attempt in range(1, retries + 1):
            written = 0
            try:
                async with session.get(track.url) as response:
                    response.raise_for_status()
                    async with aiofiles.open(temporary, "wb") as destination:
                        async for chunk in response.content.iter_chunked(64 * 1024):
                            await destination.write(chunk)
                            written += len(chunk)
                if written == 0:
                    raise ValueError("сервер вернул пустой файл")
                os.replace(temporary, target)
                LOGGER.info("Скачан %s (%d байт)", target, written)
                return DownloadResult(track.url, target, written)
            except aiohttp.ClientResponseError as error:
                temporary.unlink(missing_ok=True)
                LOGGER.warning("HTTP %d для %s", error.status, track.url)
                if error.status == 404:
                    return DownloadResult(track.url, None, 0, f"HTTP {error.status}")
                failure = f"HTTP {error.status}"
            except (aiohttp.ClientError, TimeoutError, OSError, ValueError) as error:
                temporary.unlink(missing_ok=True)
                failure = f"{type(error).__name__}: {error}"
                LOGGER.warning(
                    "Попытка %d/%d не удалась для %s: %s",
                    attempt,
                    retries,
                    track.url,
                    failure,
                )

            if attempt < retries:
                await asyncio.sleep(min(0.25 * 2 ** (attempt - 1), 2))

    return DownloadResult(track.url, None, 0, failure)


async def download_catalog(
    tracks: list[Track],
    output_dir: Path,
    *,
    concurrency: int = 20,
    retries: int = 2,
    timeout: float = 30,
) -> list[DownloadResult]:
    """Запускает задачи параллельно с общим лимитом соединений и загрузок."""
    if concurrency < 1 or retries < 1:
        raise ValueError("concurrency и retries должны быть не меньше 1")
    output_dir.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(limit=concurrency)
    client_timeout = aiohttp.ClientTimeout(total=timeout)
    async with aiohttp.ClientSession(
        connector=connector, timeout=client_timeout
    ) as session:
        tasks = [
            _download_one(track, output_dir, session, semaphore, retries)
            for track in tracks
        ]
        results = await asyncio.gather(*tasks)
    succeeded = sum(result.succeeded for result in results)
    LOGGER.info(
        "Каталог обработан: успешно %d, ошибок %d", succeeded, len(results) - succeeded
    )
    return results


async def _run(args: argparse.Namespace) -> int:
    tracks = read_catalog(args.catalog)
    results = await download_catalog(
        tracks,
        args.output_dir,
        concurrency=args.concurrency,
        retries=args.retries,
        timeout=args.timeout,
    )
    return 0 if all(result.succeeded for result in results) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Асинхронная загрузка треков из CSV")
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())

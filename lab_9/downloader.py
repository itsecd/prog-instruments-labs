"""Асинхронное скачивание изображений из CSV-файла."""

import argparse
import asyncio
import csv
import logging
from pathlib import Path
from urllib.parse import urlparse

import aiofiles
import aiohttp
from omegaconf.errors import OmegaConfBaseException

from configuration import load_config

LOGGER = logging.getLogger(__name__)


def read_urls(path: Path) -> list[str]:
    """Первый столбец CSV содержит URL; необязательный заголовок — url."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file)
        urls = [row[0].strip() for row in rows if row and row[0].strip()]
    if urls and urls[0].lower() == "url":
        urls.pop(0)
    return urls


async def download(
    session: aiohttp.ClientSession, semaphore: asyncio.Semaphore,
    url: str, index: int, directory: Path,
) -> bool:
    """Скачать один файл, удалив частичный результат при ошибке."""
    target = directory / f"image_{index:05d}"
    temporary = directory / f".image_{index:05d}.part"
    try:
        if urlparse(url).scheme.lower() not in {"http", "https"}:
            raise ValueError("поддерживаются только HTTP и HTTPS")
        async with semaphore:
            async with session.get(url) as response:
                response.raise_for_status()
                content_type = response.headers.get(
                    "Content-Type", "").split(";", 1)[0].strip().lower()
                extensions = {
                    "image/jpeg": ".jpg", "image/png": ".png",
                    "image/gif": ".gif", "image/webp": ".webp",
                    "image/svg+xml": ".svg", "image/bmp": ".bmp",
                    "image/avif": ".avif",
                }
                if content_type not in extensions:
                    actual_type = content_type or "отсутствует"
                    raise ValueError(
                        f"неподдерживаемый Content-Type: {actual_type}")
                target = target.with_suffix(extensions[content_type])
                async with aiofiles.open(temporary, "wb") as file:
                    chunks = response.content.iter_chunked(64 * 1024)
                    async for chunk in chunks:
                        await file.write(chunk)
                temporary.replace(target)
        LOGGER.info("[%d] Скачано: %s → %s", index, url, target)
        return True
    except (aiohttp.ClientError, asyncio.TimeoutError,
            OSError, ValueError) as error:
        LOGGER.error("[%d] Ошибка: %s — %s", index, url, error)
        return False
    finally:
        temporary.unlink(missing_ok=True)


async def download_all(urls: list[str], directory: Path, concurrency: int = 20,
                       timeout: float = 30) -> tuple[int, int]:
    directory.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(concurrency)
    client_timeout = aiohttp.ClientTimeout(total=timeout)
    async with aiohttp.ClientSession(timeout=client_timeout) as session:
        tasks = (download(session, semaphore, url, index, directory)
                 for index, url in enumerate(urls, 1))
        results = await asyncio.gather(*tasks)
    succeeded = sum(results)
    return succeeded, len(results) - succeeded


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("значение должно быть положительным")
    return number


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", nargs="?", type=Path,
                        help="CSV-файл со ссылками в первом столбце")
    parser.add_argument("--profile", choices=("dev", "prod"), default="dev",
                        help="профиль конфигурации (по умолчанию dev)")
    parser.add_argument("--output", type=Path,
                        help="каталог для изображений")
    parser.add_argument("--concurrency", type=positive_int,
                        help="максимум одновременных загрузок")
    parser.add_argument("--timeout", type=positive_int,
                        help="таймаут одного запроса в секундах")
    args = parser.parse_args()
    overrides = {"paths": {}, "download": {}}
    if args.csv_file is not None:
        overrides["paths"]["csv_file"] = str(args.csv_file)
    if args.output is not None:
        overrides["paths"]["output"] = str(args.output)
    if args.concurrency is not None:
        overrides["download"]["concurrency"] = args.concurrency
    if args.timeout is not None:
        overrides["download"]["timeout"] = args.timeout
    try:
        config = load_config(args.profile, overrides)
    except (OSError, ValueError, OmegaConfBaseException) as error:
        parser.error(f"Ошибка конфигурации: {error}")
    logging.basicConfig(level=config.logging.level,
                        format="%(asctime)s %(levelname)s %(message)s")
    try:
        urls = read_urls(Path(config.paths.csv_file))
        if not urls:
            parser.error("CSV-файл не содержит ссылок")
        success, failed = asyncio.run(download_all(
            urls, Path(config.paths.output),
            config.download.concurrency, config.download.timeout))
    except (OSError, UnicodeError, csv.Error) as error:
        LOGGER.error("Не удалось обработать файл или каталог: %s", error)
        return 1
    LOGGER.info("Итого: успешно %d, ошибок %d", success, failed)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

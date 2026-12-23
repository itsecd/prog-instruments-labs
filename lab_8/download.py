"""Асинхронная загрузка изображений из CSV со столбцом url."""

import argparse
import asyncio
import csv
import logging
from pathlib import Path
from urllib.parse import urlsplit

import aiofiles
import aiohttp

logger = logging.getLogger(__name__)
CHUNK_SIZE = 64 * 1024
MAX_BYTES = 20 * 1024 * 1024
FORMATS = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
}


def read_urls(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if "url" not in (reader.fieldnames or []):
            raise ValueError("В CSV нужен столбец url")
        return [(row.get("url") or "").strip() for row in reader]


async def save_image(response: aiohttp.ClientResponse, target: Path) -> None:
    """При обрыве соединения убрать только файл, созданный этой загрузкой."""
    size = 0
    created = False
    try:
        async with aiofiles.open(target, "xb") as file:
            created = True
            async for chunk in response.content.iter_chunked(CHUNK_SIZE):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise ValueError("размер больше 20 МиБ")
                await file.write(chunk)
            if not size:
                raise ValueError("пустой ответ")
    except (Exception, asyncio.CancelledError):
        if created:
            target.unlink(missing_ok=True)
        raise


async def download_one(session: aiohttp.ClientSession, url: str, folder: Path, number: int) -> Path:
    address = urlsplit(url)
    if address.scheme not in ("http", "https") or not address.hostname:
        raise ValueError("некорректная ссылка")

    async with session.get(url) as response:
        response.raise_for_status()
        extension = FORMATS.get(response.content_type)
        if not extension:
            raise ValueError(f"неподдерживаемый тип {response.content_type}")
        target = folder / f"{number:04d}{extension}"
        await save_image(response, target)
        return target


async def download_all(urls: list[str], folder: Path, limit: int, timeout: float = 30) -> int:
    """Вернуть число неудачных загрузок."""
    if limit < 1:
        raise ValueError("Число одновременных загрузок должно быть положительным")
    folder.mkdir(parents=True, exist_ok=True)
    jobs = enumerate(urls, start=1)
    completed = failed = 0

    async def worker(session: aiohttp.ClientSession) -> None:
        nonlocal completed, failed
        # Задачи берут очередную ссылку, когда заканчивают с предыдущей.
        for number, url in jobs:
            try:
                path = await download_one(session, url, folder, number)
            except (aiohttp.ClientError, OSError, ValueError) as error:
                failed += 1
                reason = "истекло время ожидания" if isinstance(error, TimeoutError) else str(error)
                logger.warning("[%d/%d] Запись %d: %s", completed + 1, len(urls), number, reason)
            else:
                logger.info("[%d/%d] Сохранён %s", completed + 1, len(urls), path.name)
            completed += 1

    settings = aiohttp.ClientTimeout(total=timeout)
    async with aiohttp.ClientSession(timeout=settings) as session, asyncio.TaskGroup() as group:
        for _ in range(min(limit, len(urls))):
            group.create_task(worker(session))

    logger.info("Скачано: %d, ошибок: %d", completed - failed, failed)
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("images"))
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    try:
        urls = read_urls(args.csv)
        failed = asyncio.run(download_all(urls, args.output, args.limit))
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

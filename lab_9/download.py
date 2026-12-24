"""Асинхронная загрузка изображений из CSV со столбцом url."""

import argparse
import asyncio
import csv
import logging
from pathlib import Path
from urllib.parse import urlsplit

import aiofiles
import aiohttp
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
from yaml import YAMLError

from settings import ENVIRONMENTS, Transfer, load_settings

logger = logging.getLogger(__name__)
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


async def save_image(response: aiohttp.ClientResponse, target: Path, transfer: Transfer) -> None:
    """При обрыве соединения убрать только файл, созданный этой загрузкой."""
    size = 0
    created = False
    try:
        async with aiofiles.open(target, "xb") as file:
            created = True
            async for chunk in response.content.iter_chunked(transfer.chunk_size):
                size += len(chunk)
                if size > transfer.max_bytes:
                    raise ValueError(f"размер больше {transfer.max_bytes} байт")
                await file.write(chunk)
            if not size:
                raise ValueError("пустой ответ")
    except (Exception, asyncio.CancelledError):
        if created:
            target.unlink(missing_ok=True)
        raise


async def download_one(
    session: aiohttp.ClientSession, url: str, folder: Path, number: int, transfer: Transfer
) -> Path:
    address = urlsplit(url)
    if address.scheme not in ("http", "https") or not address.hostname:
        raise ValueError("некорректная ссылка")

    async with session.get(url) as response:
        response.raise_for_status()
        extension = FORMATS.get(response.content_type)
        if not extension:
            raise ValueError(f"неподдерживаемый тип {response.content_type}")
        target = folder / f"{number:04d}{extension}"
        await save_image(response, target, transfer)
        return target


async def download_all(urls: list[str], folder: Path, transfer: Transfer) -> int:
    """Вернуть число неудачных загрузок."""
    folder.mkdir(parents=True, exist_ok=True)
    jobs = enumerate(urls, start=1)
    completed = failed = 0

    async def worker(session: aiohttp.ClientSession) -> None:
        nonlocal completed, failed
        # Задачи берут очередную ссылку, когда заканчивают с предыдущей.
        for number, url in jobs:
            try:
                path = await download_one(session, url, folder, number, transfer)
            except (aiohttp.ClientError, OSError, ValueError) as error:
                failed += 1
                reason = "истекло время ожидания" if isinstance(error, TimeoutError) else str(error)
                logger.warning("[%d/%d] Запись %d: %s", completed + 1, len(urls), number, reason)
            else:
                logger.info("[%d/%d] Сохранён %s", completed + 1, len(urls), path.name)
            completed += 1

    timeout = aiohttp.ClientTimeout(total=transfer.timeout)
    async with aiohttp.ClientSession(timeout=timeout) as session, asyncio.TaskGroup() as group:
        for _ in range(min(transfer.limit, len(urls))):
            group.create_task(worker(session))

    logger.info("Скачано: %d, ошибок: %d", completed - failed, failed)
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?")
    parser.add_argument("--env", choices=ENVIRONMENTS, default="prod")
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--show-config", action="store_true", help="показать настройки и выйти")
    args = parser.parse_args()
    try:
        config = load_settings(args.env, output=args.output, limit=args.limit)
        if args.show_config:
            print(OmegaConf.to_yaml(config), end="")
            return
        if args.csv is None:
            parser.error("Укажите путь к CSV-файлу")
        logging.basicConfig(level=config.log_level, format="%(levelname)s | %(message)s")
        logger.debug("Окружение %s, параметры загрузки %s", args.env, config.transfer)
        urls = read_urls(args.csv)
        failed = asyncio.run(download_all(urls, Path(config.output), config.transfer))
    except (OSError, ValueError, csv.Error, OmegaConfBaseException, YAMLError) as error:
        parser.error(str(error))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

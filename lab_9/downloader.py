import argparse
import asyncio
import csv
import logging
from pathlib import Path
from time import perf_counter

import aiohttp
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
from settings import PROFILES, ROOT, Settings, load_settings
from yaml import YAMLError

SIGNATURES = {
    "image/png": (".png", b"\x89PNG\r\n\x1a\n"),
    "image/jpeg": (".jpg", b"\xff\xd8\xff"),
    "image/gif": (".gif", b"GIF8"),
}
logger = logging.getLogger(__name__)


def read_urls(source: Path) -> list[str]:
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "url" not in reader.fieldnames:
            raise ValueError("В CSV нужен столбец url")
        return [row["url"].strip() for row in reader if (row.get("url") or "").strip()]


async def fetch(
    session: aiohttp.ClientSession, url: str, folder: Path, number: int, max_mib: int
) -> Path:
    async with session.get(url) as response:
        response.raise_for_status()
        if response.content_type not in SIGNATURES:
            raise ValueError(f"неподдерживаемый тип {response.content_type}")
        extension, signature = SIGNATURES[response.content_type]
        data = bytearray()
        async for chunk in response.content.iter_chunked(65536):
            if len(data) + len(chunk) > max_mib * 1024 * 1024:
                raise ValueError(f"превышен размер {max_mib} МиБ")
            data.extend(chunk)
        if not data.startswith(signature):
            raise ValueError("неверная сигнатура изображения")
    path = folder / f"image_{number:04d}{extension}"
    await asyncio.to_thread(path.write_bytes, data)
    return path


async def download(
    source: Path, folder: Path, limit: int, timeout: float = 15, max_mib: int = 10
) -> tuple[int, int]:
    if limit < 1:
        raise ValueError("Лимит должен быть положительным")
    logger.debug("Лимит %d, тайм-аут %s с, размер %d МиБ", limit, timeout, max_mib)
    urls = await asyncio.to_thread(read_urls, source)
    await asyncio.to_thread(folder.mkdir, parents=True, exist_ok=True)
    jobs = iter(enumerate(urls, 1))
    saved = failed = 0

    async def worker(session: aiohttp.ClientSession) -> None:
        nonlocal saved, failed
        for number, url in jobs:
            try:
                path = await fetch(session, url, folder, number, max_mib)
            except TimeoutError:
                message = "тайм-аут"
            except aiohttp.ClientResponseError as error:
                message = f"HTTP {error.status}"
            except (aiohttp.ClientError, OSError, ValueError) as error:
                message = str(error)
            else:
                saved += 1
                logger.info("[%d/%d] %s", saved + failed, len(urls), path.name)
                continue
            failed += 1
            logger.warning(
                "[%d/%d] Запись %d: %s", saved + failed, len(urls), number, message
            )

    async with (
        aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session,
        asyncio.TaskGroup() as group,
    ):
        for _ in range(min(limit, len(urls))):
            group.create_task(worker(session))
    return saved, failed


async def run(source: Path, settings: Settings) -> tuple[int, int]:
    return await download(
        source,
        ROOT / settings.output,
        settings.limit,
        settings.timeout,
        settings.max_mib,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Скачать изображения из CSV")
    parser.add_argument("csv", type=Path, nargs="?")
    parser.add_argument("--env", choices=PROFILES, default="dev")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--show-config", action="store_true")
    options = parser.parse_args()
    try:
        settings = load_settings(options.env, options.limit, options.output)
    except (OSError, ValueError, TypeError, OmegaConfBaseException, YAMLError) as error:
        parser.error(str(error))
    if options.show_config:
        print(OmegaConf.to_yaml(settings))
        return
    if options.csv is None:
        parser.error("Укажите CSV или --show-config")
    logging.basicConfig(level=settings.log_level, format="%(levelname)s | %(message)s")
    start = perf_counter()
    try:
        saved, failed = asyncio.run(run(options.csv, settings))
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(
        f"Сохранено: {saved}, ошибок: {failed}, время: {perf_counter() - start:.3f} с"
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

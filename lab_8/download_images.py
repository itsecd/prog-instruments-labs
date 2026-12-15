import argparse
import asyncio
import csv
import logging
from pathlib import Path
from tempfile import mkdtemp

import aiofiles
import aiohttp
from yarl import URL

logger = logging.getLogger(__name__)
MAX_IMAGE_BYTES = 20 * 1024 * 1024
CHUNK_SIZE = 64 * 1024
EXTENSIONS = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/gif": ".gif",
    "image/webp": ".webp",
}


def read_urls(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file, strict=True)
        if not rows.fieldnames or rows.fieldnames.count("url") != 1:
            raise ValueError("CSV must contain one 'url' column")
        urls = []
        for row in rows:
            value = (row["url"] or "").strip()
            url = URL(value)
            if url.scheme not in {"http", "https"} or not url.host:
                raise ValueError(f"CSV line {rows.line_num}: expected an HTTP(S) URL")
            urls.append(value)
    if not urls:
        raise ValueError("CSV contains no URLs")
    return urls


async def download(
    session: aiohttp.ClientSession, url: str, output: Path, number: int
) -> Path:
    partial = output / f"{number:04d}.part"
    try:
        async with session.get(url) as response:
            response.raise_for_status()
            extension = EXTENSIONS.get(response.content_type)
            if extension is None:
                raise ValueError(f"unsupported content type: {response.content_type}")
            if (response.content_length or 0) > MAX_IMAGE_BYTES:
                raise ValueError("image exceeds 20 MiB")

            size = 0
            async with aiofiles.open(partial, "wb") as file:
                async for chunk in response.content.iter_chunked(CHUNK_SIZE):
                    size += len(chunk)
                    if size > MAX_IMAGE_BYTES:
                        raise ValueError("image exceeds 20 MiB")
                    await file.write(chunk)
            if size == 0:
                raise ValueError("empty response")

        destination = output / f"{number:04d}{extension}"
        partial.replace(destination)
        return destination
    finally:
        partial.unlink(missing_ok=True)


async def download_all(urls: list[str], output: Path, concurrency: int) -> int:
    jobs = iter(enumerate(urls, start=1))
    connector = aiohttp.TCPConnector(limit=concurrency)
    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:

        async def worker() -> int:
            failures = 0
            for number, url in jobs:
                try:
                    path = await download(session, url, output, number)
                except (
                    aiohttp.ClientError,
                    TimeoutError,
                    OSError,
                    ValueError,
                ) as error:
                    failures += 1
                    logger.error("[%d/%d] %s: %s", number, len(urls), url, error)
                else:
                    logger.info("[%d/%d] %s", number, len(urls), path.name)
            return failures

        async with asyncio.TaskGroup() as group:
            workers = [
                group.create_task(worker()) for _ in range(min(concurrency, len(urls)))
            ]
    return sum(worker.result() for worker in workers)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download images listed in a CSV file")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("downloads"))
    parser.add_argument("-j", "--concurrency", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.concurrency <= 100:
        parser.error("--concurrency must be between 1 and 100")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        urls = read_urls(args.csv)
        args.output.mkdir(parents=True, exist_ok=True)
        output = Path(mkdtemp(prefix="images-", dir=args.output))
    except (OSError, ValueError, csv.Error) as error:
        logger.error("%s", error)
        return 2
    failures = asyncio.run(download_all(urls, output, args.concurrency))
    logger.info("Saved %d of %d images to %s", len(urls) - failures, len(urls), output)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())

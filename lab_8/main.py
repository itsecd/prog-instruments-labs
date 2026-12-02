import argparse
import asyncio
import csv
import logging
from pathlib import Path
from urllib.parse import urlparse

import aiofiles
import aiohttp

MAX_CONCURRENT = 20
REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=15)
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger("downloader")


def read_urls(csv_path: Path) -> list[str]:
    """Read the 'url' column from a CSV file."""
    with csv_path.open(encoding="utf-8", newline="") as f:
        return [
            row["url"].strip()
            for row in csv.DictReader(f)
            if row["url"].strip()
        ]


async def download_image(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    index: int,
    url: str,
    out_dir: Path
) -> bool:
    """Download a single image. Return True on success."""
    async with semaphore:
        try:
            async with session.get(url) as response:
                response.raise_for_status()
                data = await response.read()
                content_type = response.content_type
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            log.error("FAIL %s (%s: %s)", url, type(exc).__name__, exc)
            return False

    name = Path(urlparse(url).path).name or "image"
    if not Path(name).suffix:
        name += "." + content_type.split("/")[-1]
    path = out_dir / f"{index:02d}_{name}"
    async with aiofiles.open(path, "wb") as f:
        await f.write(data)
    log.info("OK %s -> %s (%d bytes)", url, path, len(data))
    return True


async def download_all(urls: list[str], out_dir: Path) -> None:
    """Download all images concurrently and log the progress."""
    out_dir.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    async with aiohttp.ClientSession(
        timeout=REQUEST_TIMEOUT,
        headers={"User-Agent": USER_AGENT}
    ) as session:
        tasks = [
            asyncio.create_task(
                download_image(session, semaphore, i, url, out_dir)
            )
            for i, url in enumerate(urls, start=1)
        ]
        success = 0
        for done, coro in enumerate(asyncio.as_completed(tasks), start=1):
            success += await coro
            log.info("Progress: %d/%d", done, len(tasks))
    log.info("Done: %d of %d images downloaded to %s",
             success, len(urls), out_dir)


def main() -> None:
    """Entry point: parse CLI args and start async downloading."""
    parser = argparse.ArgumentParser(description="Async image downloader")
    parser.add_argument(
        "csv",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("urls.csv")
    )
    parser.add_argument(
        "out",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("downloads")
    )
    args = parser.parse_args()

    urls = read_urls(args.csv)
    log.info("Loaded %d URLs from %s", len(urls), args.csv)
    asyncio.run(download_all(urls, args.out))


if __name__ == "__main__":
    main()

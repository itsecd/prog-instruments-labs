from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp

LOGGER = logging.getLogger(__name__)


def read_urls(source: Path) -> list[str]:
    """Read one URL per line, skipping blank and comment lines."""
    with source.open(encoding="utf-8") as file:
        urls = [line.strip() for line in file if line.strip() and not line.lstrip().startswith("#")]
    if not urls:
        raise ValueError(f"No URLs found in {source}")
    return urls


def destination_for(url: str, index: int, directory: Path) -> Path:
    filename = Path(urlsplit(url).path).name or f"download-{index}.bin"
    return directory / filename


async def download_one(
    session: aiohttp.ClientSession,
    url: str,
    destination: Path,
    semaphore: asyncio.Semaphore,
) -> Path | None:
    async with semaphore:
        try:
            async with session.get(url) as response:
                response.raise_for_status()
                destination.write_bytes(await response.read())
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as error:
            LOGGER.warning("Could not download %s: %s", url, error)
            return None
    return destination


async def download_all(urls: list[str], directory: Path, limit: int = 8) -> list[Path]:
    if limit < 1:
        raise ValueError("limit must be greater than zero")

    directory.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(limit)
    async with aiohttp.ClientSession() as session:
        results = await asyncio.gather(
            *(
                download_one(session, url, destination_for(url, index, directory), semaphore)
                for index, url in enumerate(urls, start=1)
            )
        )
    return [path for path in results if path is not None]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download URLs listed in a text file.")
    parser.add_argument("url_file", type=Path, help="UTF-8 file with one URL per line")
    parser.add_argument("--output", type=Path, default=Path("downloads"))
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        urls = read_urls(args.url_file)
        downloaded = asyncio.run(download_all(urls, args.output, args.limit))
    except (OSError, UnicodeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")

    print(f"Downloaded {len(downloaded)} of {len(urls)} URLs to {args.output}")
    return 0 if len(downloaded) == len(urls) else 1


if __name__ == "__main__":
    raise SystemExit(main())

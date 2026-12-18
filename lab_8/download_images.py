"""Download images concurrently from a CSV file with a url column."""
import argparse
import asyncio
import csv
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx

LOG = logging.getLogger(__name__)
IMAGE_EXTENSIONS = {
    "image/gif": ".gif",
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/svg+xml": ".svg",
    "image/webp": ".webp",
    "image/avif": ".avif",
}


def read_urls(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or "url" not in reader.fieldnames:
            raise ValueError("CSV must have a 'url' column")
        urls = [
            url
            for row in reader
            if (url := (row.get("url") or "").strip())
        ]
    if not urls:
        raise ValueError("CSV contains no URLs")
    return urls


async def download_image(
    client: httpx.AsyncClient, number: int, url: str, output: Path
) -> Path:
    temporary = None
    try:
        if httpx.URL(url).scheme not in {"http", "https"}:
            raise ValueError("only HTTP and HTTPS URLs are supported")

        async with client.stream("GET", url) as response:
            response.raise_for_status()
            content_type = (
                response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            )
            if not content_type.startswith("image/"):
                raise ValueError("response is not an image")

            extension = IMAGE_EXTENSIONS.get(content_type, ".img")
            destination = output / f"image_{number:04d}{extension}"
            with NamedTemporaryFile(dir=output, suffix=".part", delete=False) as file:
                temporary = Path(file.name)
                async for chunk in response.aiter_bytes(chunk_size=65536):
                    file.write(chunk)
                if file.tell() == 0:
                    raise ValueError("response is empty")
            temporary.replace(destination)
            return destination
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


async def download_all(
    urls: list[str], output: Path, limit: int, client: httpx.AsyncClient
) -> int:
    if limit < 1:
        raise ValueError("parallel limit must be positive")
    output.mkdir(parents=True, exist_ok=True)
    jobs = iter(enumerate(urls, start=1))
    completed = 0
    failed = 0

    async def worker() -> None:
        nonlocal completed, failed
        for number, url in jobs:
            try:
                destination = await download_image(client, number, url, output)
            except (httpx.HTTPError, httpx.InvalidURL, ValueError, OSError) as error:
                failed += 1
                completed += 1
                LOG.warning("[%d/%d] Row %d: %s", completed, len(urls), number, error)
            else:
                completed += 1
                LOG.info(
                    "[%d/%d] Row %d: saved %s",
                    completed, len(urls), number, destination.name,
                )

    await asyncio.gather(*(worker() for _ in range(min(limit, len(urls)))))
    LOG.info("Done: %d downloaded, %d failed", completed - failed, failed)
    return failed


async def run(urls: list[str], output: Path, limit: int) -> int:
    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=15.0,
        limits=httpx.Limits(max_connections=limit),
    ) as client:
        return await download_all(urls, output, limit, client)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path, help="CSV file with a url column")
    parser.add_argument("output", type=Path, help="destination directory")
    parser.add_argument("--limit", type=int, default=20, help="parallel downloads")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    try:
        urls = read_urls(args.csv_file)
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        parser.error(str(error))

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        return int(asyncio.run(run(urls, args.output, args.limit)) > 0)
    except OSError as error:
        LOG.error("%s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

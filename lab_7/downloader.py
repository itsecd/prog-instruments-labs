"""Async file downloader based on the Lab 8 implementation."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from urllib.parse import urlparse

import aiohttp

CHUNK_SIZE = 64 * 1024
DownloadOne = Callable[
    [aiohttp.ClientSession, str, Path, asyncio.Semaphore], Awaitable[Path]
]


async def download_one_buffered(
    session: aiohttp.ClientSession,
    url: str,
    destination: Path,
    semaphore: asyncio.Semaphore,
) -> Path:
    """Reference implementation that buffers a full response in memory."""
    async with semaphore, session.get(url) as response:
        response.raise_for_status()
        destination.write_bytes(await response.read())
    return destination


async def download_one(
    session: aiohttp.ClientSession,
    url: str,
    destination: Path,
    semaphore: asyncio.Semaphore,
) -> Path:
    """Stream a response to disk in bounded chunks."""
    async with semaphore, session.get(url) as response:
        response.raise_for_status()
        with destination.open("wb") as output:
            async for chunk in response.content.iter_chunked(CHUNK_SIZE):
                output.write(chunk)
    return destination


async def download_all(
    urls: list[str],
    directory: Path,
    limit: int = 8,
    *,
    download_one_fn: DownloadOne | None = None,
) -> list[Path]:
    """Download URLs concurrently, with the same API as the Lab 8 program."""
    if limit < 1:
        raise ValueError("limit must be at least 1")

    if download_one_fn is None:
        download_one_fn = download_one

    directory.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(limit)
    async with aiohttp.ClientSession() as session:
        tasks = [
            download_one_fn(
                session,
                url,
                directory / Path(urlparse(url).path).name,
                semaphore,
            )
            for url in urls
        ]
        return await asyncio.gather(*tasks)

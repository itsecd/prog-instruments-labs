"""Async file downloader based on the Lab 8 implementation."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from urllib.parse import urlparse

import aiohttp

DownloadOne = Callable[
    [aiohttp.ClientSession, str, Path, asyncio.Semaphore], Awaitable[Path]
]


async def download_one(
    session: aiohttp.ClientSession,
    url: str,
    destination: Path,
    semaphore: asyncio.Semaphore,
) -> Path:
    """Download one response, buffering its full body before writing the file."""
    async with semaphore:
        async with session.get(url) as response:
            response.raise_for_status()
            destination.write_bytes(await response.read())
    return destination


async def download_all(
    urls: list[str],
    directory: Path,
    limit: int = 8,
) -> list[Path]:
    """Download URLs concurrently, with the same API as the Lab 8 program."""
    if limit < 1:
        raise ValueError("limit must be at least 1")

    directory.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(limit)
    async with aiohttp.ClientSession() as session:
        tasks = [
            download_one(
                session,
                url,
                directory / Path(urlparse(url).path).name,
                semaphore,
            )
            for url in urls
        ]
        return await asyncio.gather(*tasks)

"""Correctness checks for the async downloader."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from aiohttp import ClientSession, web

from downloader import DownloadOne, download_one


@pytest.mark.asyncio
async def test_download_one_writes_response_bytes(tmp_path: Path) -> None:
    payload = b"audio-data" * 10_000

    async def handler(_request: web.Request) -> web.Response:
        return web.Response(body=payload)

    app = web.Application()
    app.router.add_get("/audio", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    assert site._server is not None
    port = site._server.sockets[0].getsockname()[1]

    try:
        destination = tmp_path / "audio.bin"
        async with ClientSession() as session:
            result = await download_one(
                session,
                f"http://127.0.0.1:{port}/audio",
                destination,
                asyncio.Semaphore(1),
            )
        assert result == destination
        assert destination.read_bytes() == payload
    finally:
        await runner.cleanup()


def test_download_all_rejects_non_positive_concurrency(tmp_path: Path) -> None:
    from downloader import download_all

    with pytest.raises(ValueError, match="limit must be at least 1"):
        asyncio.run(download_all([], tmp_path, limit=0))

import logging
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from async_downloader import download_all, read_urls


def test_read_urls_skips_blank_and_comment_lines(tmp_path: Path) -> None:
    source = tmp_path / "urls.txt"
    source.write_text("https://example.com/a.png\n\n  # ignored\nhttps://example.com/b.png\n", encoding="utf-8")

    assert read_urls(source) == ["https://example.com/a.png", "https://example.com/b.png"]


@pytest.mark.asyncio
async def test_download_all_keeps_successes_when_a_request_fails(tmp_path: Path, caplog) -> None:
    async def successful_response(_: web.Request) -> web.Response:
        return web.Response(text="image-data")

    async def failed_response(_: web.Request) -> web.Response:
        return web.Response(status=503, text="temporarily unavailable")

    app = web.Application()
    app.router.add_get("/ok.png", successful_response)
    app.router.add_get("/fail.png", failed_response)
    server = TestServer(app)
    await server.start_server()
    try:
        urls = [str(server.make_url("/ok.png")), str(server.make_url("/fail.png"))]
        with caplog.at_level(logging.WARNING):
            downloaded = await download_all(urls, tmp_path, limit=2)
    finally:
        await server.close()

    assert len(downloaded) == 1
    assert downloaded[0].name == "ok.png"
    assert downloaded[0].read_text(encoding="utf-8") == "image-data"
    assert "503" in caplog.text


def test_download_all_requires_a_positive_limit(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        import asyncio

        asyncio.run(download_all([], tmp_path, limit=0))

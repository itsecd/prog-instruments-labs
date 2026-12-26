import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio
from aiohttp import web
from async_music_downloader import Track, download_catalog


@pytest_asyncio.fixture
async def local_server() -> AsyncIterator[tuple[str, dict[str, int], web.AppRunner]]:
    state = {"active": 0, "peak": 0}

    async def serve_track(_request: web.Request) -> web.Response:
        state["active"] += 1
        state["peak"] = max(state["peak"], state["active"])
        await asyncio.sleep(0.02)
        state["active"] -= 1
        return web.Response(body=b"test audio bytes")

    async def missing_track(_request: web.Request) -> web.Response:
        return web.Response(status=404)

    app = web.Application()
    app.router.add_get("/track/{name}", serve_track)
    app.router.add_get("/missing", missing_track)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    assert site._server is not None
    port = site._server.sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}", state, runner
    await runner.cleanup()


@pytest.mark.asyncio
async def test_downloads_catalog_to_files(
    local_server: tuple[str, dict[str, int], web.AppRunner], tmp_path: Path
) -> None:
    base_url, _state, _runner = local_server
    tracks = [
        Track(f"{base_url}/track/{index}", f"track-{index}.mp3") for index in range(3)
    ]

    results = await download_catalog(tracks, tmp_path, concurrency=2)

    assert all(result.succeeded for result in results)
    assert (tmp_path / "track-1.mp3").read_bytes() == b"test audio bytes"


@pytest.mark.asyncio
async def test_http_404_is_reported_without_creating_file(
    local_server: tuple[str, dict[str, int], web.AppRunner], tmp_path: Path
) -> None:
    base_url, _state, _runner = local_server
    result = (
        await download_catalog([Track(f"{base_url}/missing", "missing.mp3")], tmp_path)
    )[0]

    assert not result.succeeded
    assert result.error == "HTTP 404"
    assert not (tmp_path / "missing.mp3").exists()


@pytest.mark.asyncio
async def test_concurrency_is_bounded_by_setting(
    local_server: tuple[str, dict[str, int], web.AppRunner], tmp_path: Path
) -> None:
    base_url, state, _runner = local_server
    tracks = [Track(f"{base_url}/track/{index}", f"{index}.mp3") for index in range(8)]

    results = await download_catalog(tracks, tmp_path, concurrency=2)

    assert all(result.succeeded for result in results)
    assert state["peak"] <= 2
    assert state["peak"] == 2

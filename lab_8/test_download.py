import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from download import download_all, read_urls


class DownloadTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.active = self.peak = 0
        self.overlap = asyncio.Event()
        app = web.Application()
        app.router.add_get("/{name}", self.respond)
        self.server = TestServer(app)
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)
        self.base = str(self.server.make_url("/"))

    async def respond(self, request):
        name = request.match_info["name"]
        if name == "missing":
            raise web.HTTPNotFound()
        if name == "text":
            return web.Response(text="Не изображение")
        if name == "empty":
            return web.Response(body=b"", content_type="image/png")
        if name == "slow":
            await asyncio.sleep(0.3)
        if name.startswith("parallel"):
            self.active += 1
            self.peak = max(self.peak, self.active)
            if self.active == 2:
                self.overlap.set()
            try:
                await asyncio.wait_for(self.overlap.wait(), timeout=2)
                await asyncio.sleep(0.02)
            finally:
                self.active -= 1
        return web.Response(body=name.encode(), content_type="image/png")

    async def test_parallel_limit_and_filenames(self):
        urls = [self.base + f"parallel{i}" for i in range(6)]
        self.assertEqual(await download_all(urls, self.folder, limit=2), 0)
        self.assertEqual(self.peak, 2)
        for i in range(6):
            path = self.folder / f"{i + 1:04d}.png"
            self.assertEqual(path.read_bytes(), f"parallel{i}".encode())

    async def test_continue_after_errors(self):
        urls = [self.base + name for name in ("missing", "text", "empty", "ok")]
        urls.insert(0, "bad-url")
        with self.assertLogs("download", level="WARNING") as logs:
            self.assertEqual(await download_all(urls, self.folder, limit=1), 4)
        self.assertEqual(len(logs.records), 4)
        self.assertEqual(list(self.folder.iterdir()), [self.folder / "0005.png"])

    async def test_timeout(self):
        with self.assertLogs("download", level="WARNING"):
            errors = await download_all([self.base + "slow"], self.folder, 1, timeout=0.1)
        self.assertEqual(errors, 1)
        self.assertFalse(list(self.folder.iterdir()))

    async def test_cleanup_and_existing_files(self):
        existing = self.folder / "0001.png"
        existing.write_bytes(b"original")
        with (
            patch("download.MAX_BYTES", 3),
            patch("download.CHUNK_SIZE", 2),
            self.assertLogs("download", level="WARNING"),
        ):
            errors = await download_all([self.base + "ok", self.base + "large"], self.folder, 2)
        self.assertEqual(errors, 2)
        self.assertEqual(existing.read_bytes(), b"original")
        self.assertFalse((self.folder / "0002.png").exists())

    async def test_invalid_limit(self):
        with self.assertRaises(ValueError):
            await download_all([], self.folder, 0)

    def test_csv(self):
        path = self.folder / "images.csv"
        path.write_text('url\n"https://example.org/a,b.png"\n', encoding="utf-8-sig")
        self.assertEqual(read_urls(path), ["https://example.org/a,b.png"])
        path.write_text("name\nphoto.png\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            read_urls(path)

import asyncio
import tempfile
import unittest
from pathlib import Path

from aiohttp import web
from downloader import download_all, read_urls


class DownloaderTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.active = 0
        self.maximum = 0

        async def image(request):
            self.active += 1
            self.maximum = max(self.maximum, self.active)
            await asyncio.sleep(0.05)
            self.active -= 1
            return web.Response(body=b"image data", content_type="image/png")

        async def bad_type(request):
            return web.Response(text="not an image")

        app = web.Application()
        app.router.add_get("/image", image)
        app.router.add_get("/bad", bad_type)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = self.runner.addresses[0][1]
        self.base = f"http://127.0.0.1:{port}"
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)

    async def asyncTearDown(self):
        await self.runner.cleanup()
        self.temp.cleanup()

    async def test_success_failures_and_limit(self):
        urls = [self.base + "/image"] * 5 + [
            self.base + "/missing", self.base + "/bad", "file:///tmp/x"]
        result = await download_all(urls, self.directory, concurrency=2)
        self.assertEqual(result, (5, 3))
        self.assertEqual(self.maximum, 2)
        self.assertEqual(len(list(self.directory.glob("*.png"))), 5)
        self.assertEqual(
            (self.directory / "image_00001.png").read_bytes(), b"image data")
        self.assertFalse(list(self.directory.glob("*.part")))

    async def test_timeout(self):
        result = await download_all(
            [self.base + "/image"], self.directory, timeout=0.001)
        self.assertEqual(result, (0, 1))
        self.assertFalse(list(self.directory.iterdir()))

    def test_csv(self):
        path = self.directory / "urls.csv"
        path.write_text(
            "url,description\nhttps://example.com/a.png,test\n\n",
            encoding="utf-8")
        self.assertEqual(read_urls(path), ["https://example.com/a.png"])


if __name__ == "__main__":
    unittest.main()

"""Exercise the downloader without contacting any external service."""
import asyncio
import tempfile
import unittest
from pathlib import Path

import httpx

from download_images import download_all, read_urls


class DownloaderTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def test_reads_csv_with_bom_and_rejects_missing_header(self):
        csv_file = self.directory / "images.csv"
        csv_file.write_text("url\n https://example.test/a.png \n", encoding="utf-8-sig")
        self.assertEqual(read_urls(csv_file), ["https://example.test/a.png"])
        csv_file.write_text("link\nhttps://example.test/a.png\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "url"):
            read_urls(csv_file)

    async def test_parallel_limit(self):
        active = 0
        peak = 0

        async def handler(request):
            nonlocal active, peak
            active += 1
            peak = max(active, peak)
            try:
                await asyncio.sleep(0.02)
                return httpx.Response(
                    200, headers={"content-type": "image/png"}, content=b"png"
                )
            finally:
                active -= 1

        urls = [f"https://example.test/{n}.png" for n in range(5)]
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with self.assertLogs("download_images", level="INFO") as logs:
                failed = await download_all(urls, self.directory, 2, client)
        self.assertEqual(failed, 0)
        self.assertEqual(peak, 2)
        self.assertEqual(len(list(self.directory.glob("*.png"))), 5)
        self.assertIn("Done: 5 downloaded, 0 failed", logs.output[-1])

    async def test_errors_do_not_stop_the_batch(self):
        async def handler(request):
            if request.url.path == "/missing":
                return httpx.Response(404)
            if request.url.path == "/timeout":
                raise httpx.ReadTimeout("simulated timeout", request=request)
            if request.url.path == "/html":
                return httpx.Response(200, headers={"content-type": "text/html"})
            if request.url.path == "/empty":
                return httpx.Response(200, headers={"content-type": "image/png"})
            return httpx.Response(
                200, headers={"content-type": "image/png"}, content=b"png"
            )

        paths = ["missing", "timeout", "html", "empty", "ok"]
        urls = [f"https://example.test/{path}" for path in paths]
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with self.assertLogs("download_images", level="WARNING") as logs:
                failed = await download_all(urls, self.directory, 2, client)
        self.assertEqual(failed, 4)
        self.assertEqual(len(logs.output), 4)
        self.assertEqual(
            [path.name for path in self.directory.iterdir()], ["image_0005.png"]
        )
        self.assertEqual((self.directory / "image_0005.png").read_bytes(), b"png")

    async def test_invalid_limit_is_rejected(self):
        async with httpx.AsyncClient() as client:
            with self.assertRaisesRegex(ValueError, "positive"):
                await download_all([], self.directory, 0, client)


if __name__ == "__main__":
    unittest.main()

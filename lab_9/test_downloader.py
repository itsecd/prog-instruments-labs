import logging
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from demo import PNG, ImageService, write_csv
from downloader import download


class DownloadTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "urls.csv"
        self.output = self.root / "out"
        self.service = ImageService()

    async def test_limit_and_content(self) -> None:
        async with self.service.server() as server:
            write_csv(self.source, [str(server.make_url(f"/{n}")) for n in range(6)])
            self.assertEqual(await download(self.source, self.output, 2), (6, 0))
        self.assertEqual(self.service.peak, 2)
        files = list(self.output.glob("*.png"))
        self.assertEqual(len(files), 6)
        for file in files:
            self.assertEqual(file.read_bytes(), PNG)

    async def test_bad_responses_do_not_stop_queue(self) -> None:
        async with self.service.server() as server:
            paths = ["/missing", "/text", "/broken", "/ok"]
            write_csv(self.source, [str(server.make_url(path)) for path in paths])
            with self.assertLogs("downloader", logging.WARNING) as warnings:
                self.assertEqual(await download(self.source, self.output, 1), (1, 3))
        self.assertEqual(len(warnings.output), 3)
        self.assertEqual(list(self.output.iterdir()), [self.output / "image_0004.png"])

    async def test_timeout(self) -> None:
        async with self.service.server() as server:
            write_csv(self.source, [str(server.make_url("/slow"))])
            with self.assertLogs("downloader", logging.WARNING) as warnings:
                self.assertEqual(
                    await download(self.source, self.output, 1, 0.01), (0, 1)
                )
            self.assertIn("тайм-аут", warnings.output[0])

    async def test_empty_list(self) -> None:
        write_csv(self.source, [])
        self.assertEqual(await download(self.source, self.output, 4), (0, 0))

    async def test_missing_column(self) -> None:
        self.source.write_text("name\nphoto\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "url"):
            await download(self.source, self.output, 1)

    async def test_invalid_limit(self) -> None:
        with self.assertRaisesRegex(ValueError, "Лимит"):
            await download(self.source, self.output, 0)

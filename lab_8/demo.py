import asyncio
import base64
import csv
import logging
from pathlib import Path
from time import perf_counter

from aiohttp import web
from aiohttp.test_utils import TestServer
from downloader import ROOT, download

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUB"
    "AScY42YAAAAASUVORK5CYII="
)


class ImageService:
    def __init__(self) -> None:
        self.active = 0
        self.peak = 0

    async def handle(self, request: web.Request) -> web.Response:
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(0.10)
            if request.path == "/missing":
                raise web.HTTPNotFound()
            if request.path == "/text":
                return web.Response(text="Текст")
            if request.path == "/broken":
                return web.Response(body=b"bad", content_type="image/png")
            return web.Response(body=PNG, content_type="image/png")
        finally:
            self.active -= 1

    def server(self) -> TestServer:
        app = web.Application()
        app.router.add_get("/{name}", self.handle)
        return TestServer(app, host="127.0.0.1")


def write_csv(path: Path, urls: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["url"])
        writer.writerows([url] for url in urls)


async def demo() -> None:
    service = ImageService()
    folder = ROOT / "demo_output"
    folder.mkdir(exist_ok=True)
    source = folder / "urls.csv"
    paths = [f"/{n}.png" for n in range(10)] + ["/missing", "/text"]
    async with service.server() as server:
        write_csv(source, [str(server.make_url(path)) for path in paths])
        for limit in (1, 4):
            service.peak = 0
            start = perf_counter()
            saved, failed = await download(source, folder / f"limit_{limit}", limit)
            elapsed = perf_counter() - start
            print(
                f"Лимит: {limit}, пик запросов: {service.peak}, сохранено: {saved}, "
                f"ошибок: {failed}, время: {elapsed:.3f} с",
                flush=True,
            )
            if (saved, failed) != (10, 2) or not 1 <= service.peak <= limit:
                raise RuntimeError("Проверьте результаты демонстрации")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)
    asyncio.run(demo())

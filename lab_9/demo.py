import asyncio
import base64
import csv
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from aiohttp import web
from aiohttp.test_utils import TestServer
from downloader import run
from settings import PROFILES, load_settings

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
    with TemporaryDirectory() as temp:
        source = Path(temp) / "urls.csv"
        async with service.server() as server:
            write_csv(source, [str(server.make_url(f"/{n}.png")) for n in range(12)])
            for profile in PROFILES:
                settings = load_settings(profile, output=Path(temp) / profile)
                logging.getLogger("downloader").setLevel(settings.log_level)
                service.peak = 0
                start = perf_counter()
                saved, failed = await run(source, settings)
                elapsed = perf_counter() - start
                print(
                    f"{profile}: лимит {settings.limit}, пик {service.peak}, "
                    f"тайм-аут {settings.timeout} с, {settings.log_level}, "
                    f"сохранено {saved}, ошибок {failed}, время {elapsed:.3f} с",
                    flush=True,
                )
                if (saved, failed) != (
                    12,
                    0,
                ) or not 1 <= service.peak <= settings.limit:
                    raise RuntimeError("Проверьте результаты демонстрации")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
    asyncio.run(demo())

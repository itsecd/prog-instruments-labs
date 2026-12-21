"""Самодостаточная демонстрация реальных HTTP-загрузок без интернета."""

import asyncio
import csv
import logging
import struct
import zlib
from pathlib import Path
from time import perf_counter

from aiohttp import web

from downloader import download_all, read_urls


OUTPUT = Path(__file__).with_name("downloads")
DELAY = 0.25
LIMIT = 3


def make_png(red: int) -> bytes:
    """Создать корректное тестовое PNG-изображение размером 1×1."""
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes([0, red, 120, 200])))
        + chunk(b"IEND", b"")
    )


def write_csv(path, urls):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["url"])
        writer.writerows([url] for url in urls)


async def main():
    active = 0
    peak = 0

    async def handler(request):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            name = request.match_info["name"]
            await asyncio.sleep(0.7 if name == "slow" else DELAY)
            if name == "missing":
                raise web.HTTPNotFound()
            if name == "text":
                return web.Response(text="Not an image")
            if name == "slow":
                return web.Response(body=make_png(10), content_type="image/png")
            return web.Response(
                body=make_png(int(name) * 30), content_type="image/png"
            )
        finally:
            active -= 1

    app = web.Application()
    app.router.add_get("/images/{name}", handler)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()

    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        base = f"http://127.0.0.1:{port}/images"

        await asyncio.to_thread(OUTPUT.mkdir, parents=True, exist_ok=True)
        csv_path = OUTPUT / "demo_urls.csv"
        urls = [
            f"{base}/{name}"
            for name in (1, 2, 3, 4, 5, 6, "missing", "text")
        ]
        await asyncio.to_thread(write_csv, csv_path, urls)
        urls = await asyncio.to_thread(read_urls, csv_path)

        async def measure(label, limit, folder):
            nonlocal peak
            peak = 0
            started = perf_counter()
            results = await download_all(urls, folder, limit=limit)
            elapsed = perf_counter() - started
            saved = sum(result.error is None for result in results)
            print(
                f"{label}: {elapsed:.3f} с; "
                f"пик запросов={peak}; скачано={saved}; ошибок={len(results)-saved}"
            )
            assert saved == 6 and len(results) == 8
            assert peak <= limit
            assert all(
                item.path.read_bytes() == make_png(item.index * 30)
                for item in results if item.error is None
            )
            assert results[6].error and results[7].error
            return elapsed, peak

        sequential, sequential_peak = await measure(
            "Последовательно", 1, OUTPUT / "sequential"
        )
        concurrent, concurrent_peak = await measure(
            "Асинхронно", LIMIT, OUTPUT / "concurrent"
        )
        assert sequential_peak == 1
        assert concurrent_peak > 1

        # Отдельная проверка искусственно медленного сервера.
        results = await download_all(
            [f"{base}/slow"], OUTPUT / "timeout_check", limit=1, timeout=0.1
        )
        assert results[0].error == "Истекло время ожидания ответа"
        print(f"Ускорение: {sequential / concurrent:.2f} раза")
        print("Проверки ограничения конкурентности, файлов и ошибок пройдены.")
        print(f"Изображения: {OUTPUT / 'concurrent'}")
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    asyncio.run(main())

"""Асинхронная загрузка изображений из CSV-файла."""

import argparse
import asyncio
import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import aiohttp


LOGGER = logging.getLogger("image_downloader")
MAX_IMAGE_SIZE = 5 * 1024 * 1024
IMAGE_EXTENSIONS = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "image/bmp": ".bmp",
    "image/svg+xml": ".svg",
    "image/x-icon": ".ico",
    "image/vnd.microsoft.icon": ".ico",
}


@dataclass
class DownloadResult:
    index: int
    path: Path | None = None
    size: int = 0
    error: str | None = None


def read_urls(csv_path: Path) -> list[str]:
    """Прочитать столбец url, сохранив порядок строк."""
    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or "url" not in reader.fieldnames:
            raise ValueError("CSV должен содержать столбец url")
        return [(row["url"] or "").strip() for row in reader]


def save_image(path: Path, data: bytearray) -> None:
    """Записать файл через временный путь, не оставляя обрезанных файлов."""
    temporary = path.with_suffix(path.suffix + ".part")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


async def download_one(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    index: int,
    url: str,
    output_dir: Path,
) -> DownloadResult:
    """Скачать одно изображение или вернуть описание ошибки."""
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("Некорректный HTTP/HTTPS URL")

        # Семафор ограничивает число одновременно выполняемых загрузок.
        async with semaphore:
            async with session.get(url) as response:
                response.raise_for_status()
                extension = IMAGE_EXTENSIONS.get(response.content_type)
                if extension is None:
                    raise ValueError(
                        f"Неподдерживаемый Content-Type: "
                        f"{response.content_type}"
                    )
                if (
                    response.content_length is not None
                    and response.content_length > MAX_IMAGE_SIZE
                ):
                    raise ValueError("Размер изображения превышает 5 МиБ")

                # Читаем тело асинхронно с ограничением объёма.
                data = bytearray()
                async for chunk in response.content.iter_chunked(65536):
                    if len(data) + len(chunk) > MAX_IMAGE_SIZE:
                        raise ValueError("Размер изображения превышает 5 МиБ")
                    data.extend(chunk)

            if not data:
                raise ValueError("Сервер вернул пустое изображение")

            path = output_dir / f"image_{index:04d}{extension}"
            # Запись на диск не блокирует цикл событий.
            await asyncio.to_thread(save_image, path, data)

        LOGGER.info("[%d] Saved %s (%d bytes)", index, path.name, len(data))
        return DownloadResult(index=index, path=path, size=len(data))

    except asyncio.TimeoutError:
        error = "Истекло время ожидания ответа"
    except (aiohttp.ClientError, ValueError, OSError) as exc:
        error = str(exc)

    LOGGER.warning("[%d] Download failed: %s", index, error)
    return DownloadResult(index=index, error=error)


async def download_all(
    urls: list[str], output_dir: Path, limit: int = 20,
    timeout: float = 10.0,
) -> list[DownloadResult]:
    """Запустить загрузки конкурентно через одну HTTP-сессию."""
    if limit < 1 or timeout <= 0:
        raise ValueError("limit и timeout должны быть положительными")

    await asyncio.to_thread(output_dir.mkdir, parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(limit)
    connector = aiohttp.TCPConnector(limit=limit)
    request_timeout = aiohttp.ClientTimeout(total=timeout)

    async with aiohttp.ClientSession(
        connector=connector, timeout=request_timeout
    ) as session:
        tasks = [
            asyncio.create_task(
                download_one(session, semaphore, index, url, output_dir)
            )
            for index, url in enumerate(urls, start=1)
        ]
        return await asyncio.gather(*tasks)


async def run(csv_path: Path, output_dir: Path, limit: int, timeout: float):
    urls = await asyncio.to_thread(read_urls, csv_path)
    started = perf_counter()
    results = await download_all(urls, output_dir, limit, timeout)
    elapsed = perf_counter() - started
    saved = sum(result.error is None for result in results)

    print("\n--- Результаты загрузки ---")
    print(f"Всего URL: {len(results)}")
    print(f"Скачано: {saved}")
    print(f"Ошибок: {len(results) - saved}")
    print(f"Время: {elapsed:.3f} с")
    print(f"Каталог: {output_dir.resolve()}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path, help="CSV со столбцом url")
    parser.add_argument("--output", type=Path, default=Path("downloads"))
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()
    if args.limit < 1 or args.timeout <= 0:
        parser.error("--limit и --timeout должны быть положительными")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    try:
        results = asyncio.run(
            run(args.csv_file, args.output, args.limit, args.timeout)
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Ошибка: {exc}\n")

    raise SystemExit(int(any(result.error for result in results)))


if __name__ == "__main__":
    main()

import argparse
import asyncio
import csv
import logging
import re
from pathlib import Path
from urllib.parse import urlparse

import aiofiles
import aiohttp

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("async_downloader")


def read_urls_from_csv(csv_path: Path) -> list[str]:
    """Читает URL-адреса из CSV-файла (колонка 'url' или первый столбец)."""
    urls: list[str] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return urls

        # Определяем индекс колонки с URL
        header_lower = [col.strip().lower() for col in header]
        if "url" in header_lower:
            url_idx = header_lower.index("url")
            rows = reader
        else:
            # Если заголовка нет, считаем первую строку данными
            url_idx = 0
            rows = [header, *reader]  # type: ignore[list-item]

        for row_num, row in enumerate(rows, start=2):
            if len(row) <= url_idx:
                logger.warning("Строка %d пропущена: недостаточно колонок", row_num)
                continue
            url = row[url_idx].strip()
            if url.startswith(("http://", "https://")):
                urls.append(url)
            else:
                logger.warning("Строка %d пропущена: некорректный URL '%s'", row_num, url)

    return urls


def build_filename(index: int, url: str, content_type: str | None = None) -> str:
    """Формирует безопасное уникальное имя файла на основе URL и индекса."""
    parsed = urlparse(url)
    name = Path(parsed.path).name
    # Очищаем имя от недопустимых символов
    name = re.sub(r"[^\w.\-]", "_", name)

    if not name or "." not in name:
        ext = ".jpg"
        if content_type:
            mime_map = {
                "image/jpeg": ".jpg",
                "image/png": ".png",
                "image/gif": ".gif",
                "image/webp": ".webp",
                "image/svg+xml": ".svg",
            }
            ext = mime_map.get(content_type.split(";")[0].strip(), ".bin")
        name = f"image{ext}"

    return f"{index:04d}_{name}"


async def download_one(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    url: str,
    index: int,
    output_dir: Path,
    retries: int = 2,
) -> bool:
    """Скачивает одно изображение с ограничением параллелизма и retry."""
    async with semaphore:
        for attempt in range(1, retries + 2):
            try:
                async with session.get(url) as response:
                    if response.status != 200:
                        raise aiohttp.ClientResponseError(
                            response.request_info,
                            response.history,
                            status=response.status,
                            message=f"HTTP {response.status}",
                        )

                    content_type = response.headers.get("Content-Type", "")
                    if content_type and not content_type.startswith("image/"):
                        raise ValueError(f"Ожидалось изображение, получено: {content_type}")

                    data = await response.read()
                    filename = build_filename(index, url, content_type)
                    file_path = output_dir / filename

                    async with aiofiles.open(file_path, "wb") as f:
                        await f.write(data)

                logger.info("OK [%d]: %s -> %s (%d байт)", index, url, filename, len(data))
                return True

            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, OSError) as exc:
                if attempt <= retries:
                    logger.warning(
                        "Повтор %d/%d для %s после ошибки: %s",
                        attempt,
                        retries,
                        url,
                        exc,
                    )
                    await asyncio.sleep(1.5 * attempt)
                else:
                    logger.error("FAIL [%d]: %s — %s", index, url, exc)
                    return False
    return False


async def download_all(
    urls: list[str],
    output_dir: Path,
    max_concurrent: int = 20,
    timeout_sec: float = 30.0,
) -> None:
    """Запускает асинхронную загрузку всех URL с ограничением max_concurrent."""
    output_dir.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(max_concurrent)
    timeout = aiohttp.ClientTimeout(total=timeout_sec)
    headers = {"User-Agent": "AsyncImageDownloader/1.0"}

    total = len(urls)
    completed = 0
    success_count = 0

    async def worker(index: int, url: str) -> bool:
        nonlocal completed, success_count
        result = await download_one(session, semaphore, url, index, output_dir)
        completed += 1
        if result:
            success_count += 1
        logger.info("Прогресс: %d/%d (успешно: %d)", completed, total, success_count)
        return result

    connector = aiohttp.TCPConnector(limit=max_concurrent)
    async with aiohttp.ClientSession(
        connector=connector, timeout=timeout, headers=headers
    ) as session:
        tasks = [asyncio.create_task(worker(i, url)) for i, url in enumerate(urls, 1)]
        results = await asyncio.gather(*tasks, return_exceptions=False)

    failed = results.count(False)
    logger.info("Готово! Всего: %d, успешно: %d, ошибок: %d", total, success_count, failed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Асинхронная скачивалка изображений из CSV")
    parser.add_argument("csv_file", type=Path, help="Путь к CSV-файлу со ссылками")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("downloads"),
        help="Каталог для сохранения (по умолчанию: downloads)",
    )
    parser.add_argument(
        "-c",
        "--concurrency",
        type=int,
        default=20,
        help="Максимум одновременных загрузок (по умолчанию: 20)",
    )
    parser.add_argument(
        "-t",
        "--timeout",
        type=float,
        default=30.0,
        help="Таймаут на запрос в секундах (по умолчанию: 30)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.csv_file.exists():
        logger.critical("Файл не найден: %s", args.csv_file)
        raise SystemExit(1)

    urls = read_urls_from_csv(args.csv_file)
    if not urls:
        logger.warning("В CSV не найдено ни одного корректного URL.")
        return

    logger.info(
        "Найдено %d URL. Параллельных загрузок: %d. Каталог: %s",
        len(urls),
        args.concurrency,
        args.output,
    )
    asyncio.run(
        download_all(
            urls=urls,
            output_dir=args.output,
            max_concurrent=args.concurrency,
            timeout_sec=args.timeout,
        )
    )


if __name__ == "__main__":
    main()
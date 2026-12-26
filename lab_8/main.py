import asyncio
import csv
from pathlib import Path
from urllib.parse import urlparse

import aiofiles
import aiohttp
from loguru import logger

INPUT_CSV = Path("urls.csv")
OUTPUT_DIR = Path("downloads")
CONCURRENCY = 20
TIMEOUT = 10.0


def load_urls(csv_path: Path) -> list[str]:
    """
    Читает список URL из CSV-файла или типа того
    """
    urls = []
    with csv_path.open(encoding="utf-8", newline="") as file:
        for row in csv.reader(file):
            if row and row[0].strip() and row[0].strip().lower() != "url":
                urls.append(row[0].strip())
    return urls


async def download_one(
    index: int,
    url: str,
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    output_dir: Path,
) -> tuple[bool, str]:
    """
    Асинхронно скачивает одну картинку или типа того
    """
    async with semaphore:
        try:
            async with session.get(url) as response:
                if response.status != 200:
                    return False, f"Увынск: HTTP {response.status} при запросе {url}"
                data = await response.read()

            ext = Path(urlparse(url).path).suffix.lower() or ".jpg"
            filename = f"o_algo_image_{index:03d}{ext}"

            async with aiofiles.open(output_dir / filename, mode="wb") as file:
                await file.write(data)

            return True, f"Скачано: {filename} <- {url}"
        except (TimeoutError, aiohttp.ClientError, OSError) as e:
            return False, f"Увынск при скачивании {url}: {e}"


async def main() -> None:
    urls = load_urls(INPUT_CSV)
    if not urls:
        logger.warning(
            "Увынск, в файле {} не найдено ни одного URL или типа того", INPUT_CSV
        )
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    total = len(urls)
    ok_count = 0

    logger.info(
        "Прайм, найдено ссылок в {}: {}. Параллельно: {} или типа того",
        INPUT_CSV,
        total,
        CONCURRENCY,
    )

    semaphore = asyncio.Semaphore(CONCURRENCY)
    timeout = aiohttp.ClientTimeout(total=TIMEOUT)

    async with aiohttp.ClientSession(timeout=timeout) as session:
        tasks = [
            asyncio.create_task(download_one(i, url, session, semaphore, OUTPUT_DIR))
            for i, url in enumerate(urls, start=1)
        ]
        for done, future in enumerate(asyncio.as_completed(tasks), start=1):
            ok, msg = await future
            if ok:
                ok_count += 1
                logger.info("[{}/{}] {}", done, total, msg)
            else:
                logger.error("[{}/{}] {}", done, total, msg)

    logger.info(
        "Прайм. Готово | Успешно: {} | Ошибок: {} или типа того",
        ok_count,
        total - ok_count,
    )


if __name__ == "__main__":
    asyncio.run(main())

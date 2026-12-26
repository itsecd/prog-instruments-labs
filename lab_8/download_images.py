import argparse
import asyncio
import csv
import logging
import mimetypes
from pathlib import Path
from tempfile import NamedTemporaryFile

import aiohttp


async def download(session, folder, number, url):
    temp_path = None
    try:
        async with session.get(url) as response:
            response.raise_for_status()
            if not response.content_type.startswith("image/"):
                raise ValueError(f"ожидалось изображение, получено {response.content_type}")
            extension = mimetypes.guess_extension(response.content_type) or ".img"
            target = folder / f"{number}{extension}"
            with NamedTemporaryFile(dir=folder, delete=False) as file:
                temp_path = Path(file.name)
                async for chunk in response.content.iter_chunked(65536):
                    file.write(chunk)
            temp_path.replace(target)
        logging.info("Скачано: %s", target.name)
        return True
    except (aiohttp.ClientError, TimeoutError, ValueError, OSError) as error:
        logging.warning("Не удалось скачать %s: %s", url, error)
        return False
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


async def main(csv_file, folder):
    with csv_file.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if "url" not in (reader.fieldnames or []):
            raise ValueError("В CSV нужен столбец url")
        urls = [row["url"].strip() for row in reader if row.get("url", "").strip()]

    folder.mkdir(parents=True, exist_ok=True)
    connector = aiohttp.TCPConnector(limit=20)
    timeout = aiohttp.ClientTimeout(total=30)
    pending = iter(enumerate(urls, start=1))
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        async def worker():
            saved = 0
            for number, url in pending:
                saved += await download(session, folder, number, url)
            return saved

        counts = await asyncio.gather(*(worker() for _ in range(min(20, len(urls)))))
    saved = sum(counts)
    logging.info("Скачано: %d из %d", saved, len(urls))
    return saved == len(urls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Скачать изображения из CSV")
    parser.add_argument("csv_file", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        success = asyncio.run(main(args.csv_file, args.folder))
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Ошибка: {error}\n")
    raise SystemExit(0 if success else 1)

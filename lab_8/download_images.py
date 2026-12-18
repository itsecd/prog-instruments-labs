import argparse
import asyncio
import csv
import logging
import mimetypes
from pathlib import Path

import aiohttp


async def download_image(session, semaphore, url, number, folder):
    async with semaphore:
        try:
            async with session.get(url) as response:
                response.raise_for_status()
                if not response.content_type.startswith('image/'):
                    logging.error('Не изображение: %s', url)
                    return False
                extension = mimetypes.guess_extension(response.content_type)
                if response.content_type == 'image/jpeg':
                    extension = '.jpg'
                path = folder / f'{number}{extension or ".img"}'
                data = await response.read()
            await asyncio.to_thread(path.write_bytes, data)
            logging.info('Скачано: %s', path.name)
            return True
        except (aiohttp.ClientError, TimeoutError, OSError) as error:
            logging.error('Не удалось скачать %s: %s', url, error)
            return False


async def main(csv_path, folder):
    with csv_path.open(encoding='utf-8-sig', newline='') as file:
        urls = [row['url'].strip() for row in csv.DictReader(file)]
    urls = [url for url in urls if url]
    folder.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(20)
    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        results = await asyncio.gather(*(
            download_image(session, semaphore, url, number, folder)
            for number, url in enumerate(urls, 1)
        ))
    logging.info('Скачано: %d из %d', sum(results), len(urls))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('csv', type=Path)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format='%(levelname)s: %(message)s'
    )
    asyncio.run(main(args.csv, args.folder))

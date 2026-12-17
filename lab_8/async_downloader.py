import asyncio
from pathlib import Path
from urllib.parse import urlparse

async def download_one(session, url: str, destination: Path, semaphore: asyncio.Semaphore) -> Path:
    async with semaphore:
        async with session.get(url) as response:
            response.raise_for_status()
            destination.write_bytes(await response.read())
    return destination

async def download_all(urls: list[str], directory: Path, limit: int = 8) -> list[Path]:
    import aiohttp
    directory.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(limit)
    async with aiohttp.ClientSession() as session:
        tasks = [download_one(session, url, directory / Path(urlparse(url).path).name, semaphore) for url in urls]
        return await asyncio.gather(*tasks)

if __name__ == "__main__":
    import sys
    print(asyncio.run(download_all(sys.argv[1:], Path("downloads"))))

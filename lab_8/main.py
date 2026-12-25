import argparse
import asyncio
import csv
import logging
from pathlib import Path

import aiohttp

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("monitor")


def read_sites(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return [row for row in csv.DictReader(file) if row["url"].strip()]


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Value must be positive")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description="Async website monitor")
    parser.add_argument("--csv", type=Path, default=Path("sites.csv"))
    parser.add_argument("--interval", type=positive_int, default=10)
    parser.add_argument("--concurrency", type=positive_int, default=10)
    return parser.parse_args()


async def check_site(session, semaphore, url):
    async with semaphore:
        try:
            async with session.get(url, allow_redirects=True) as response:
                return response.status
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            log.warning("Check failed for %s: %s", url, type(exc).__name__)
            return None


async def check_all(session, semaphore, sites):
    return await asyncio.gather(*(
        check_site(session, semaphore, site["url"].strip()) for site in sites
    ))


async def run_once(sites, concurrency):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as session:
        statuses = await check_all(session, asyncio.Semaphore(concurrency), sites)
        for site, status in zip(sites, statuses):
            log.info("%s: %s", site["url"], status)


def main():
    args = parse_args()
    asyncio.run(run_once(read_sites(args.csv), args.concurrency))


if __name__ == "__main__":
    main()

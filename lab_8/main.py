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


def is_up(status):
    return status is not None and 200 <= status < 400


async def send_alert(session, site, previous, current):
    message = f"{site['url']} is DOWN: {previous} -> {current}"
    contact = site["contact"].strip()
    log.warning("ALERT for %s: %s", "webhook" if contact.startswith(("http://", "https://")) else contact, message)
    if contact.startswith(("http://", "https://")):
        try:
            async with session.post(contact, json={"text": message}) as response:
                response.raise_for_status()
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            log.error("Alert delivery failed: %s", type(exc).__name__)


async def monitor(sites, interval, concurrency):
    semaphore = asyncio.Semaphore(concurrency)
    previous = {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as session:
        while True:
            statuses = await check_all(session, semaphore, sites)
            alerts = []
            for index, (site, status) in enumerate(zip(sites, statuses)):
                if index not in previous:
                    log.info("Initial status %s: %s", site["url"], status)
                elif previous[index] != status:
                    log.info("Status changed %s: %s -> %s", site["url"], previous[index], status)
                    if is_up(previous[index]) and not is_up(status):
                        alerts.append(send_alert(session, site, previous[index], status))
                previous[index] = status
            await asyncio.gather(*alerts)
            await asyncio.sleep(interval)


def main():
    args = parse_args()
    sites = read_sites(args.csv)
    if not sites:
        raise SystemExit("No sites configured")
    try:
        asyncio.run(monitor(sites, args.interval, args.concurrency))
    except KeyboardInterrupt:
        log.info("Monitoring stopped")


if __name__ == "__main__":
    main()

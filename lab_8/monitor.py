import asyncio
import csv
import logging
import ssl
import time
from pathlib import Path
from urllib.parse import urlparse

import aiohttp
import certifi

SITES_FILE = Path(__file__).with_name("sites.csv")
INTERVAL = 30
TIMEOUT = 10
CONCURRENCY = 20


def read_sites():
    with SITES_FILE.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"url", "ntfy_topic"}.issubset(reader.fieldnames):
            raise ValueError("CSV must contain 'url' and 'ntfy_topic' columns")
        sites = []
        for row in reader:
            url = (row.get("url") or "").strip()
            topic = (row.get("ntfy_topic") or "").strip()
            if not url:
                continue
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError(f"Invalid URL: {url}")
            if not topic or topic == "YOUR_NTFY_TOPIC":
                raise ValueError(f"Set an ntfy topic for {url} in sites.csv")
            sites.append((url, topic))

    if not sites:
        raise ValueError("CSV contains no site URLs")
    return sites


async def check_site(session, url, semaphore):
    async with semaphore:
        try:
            async with session.head(url, allow_redirects=True) as response:
                if response.status not in (405, 501):
                    return response.status, None
            async with session.get(url, allow_redirects=True) as response:
                return response.status, None
        except (aiohttp.ClientError, asyncio.TimeoutError) as error:
            return None, f"{type(error).__name__}: {error}"


async def send_alert(session, topic, text):
    try:
        async with session.post(
            f"https://ntfy.sh/{topic}",
            data=text.encode("utf-8"),
            headers={"Title": "Website monitor alert"},
        ) as response:
            if response.status >= 400:
                logging.error("ntfy alert failed (HTTP %s)", response.status)
            else:
                logging.info("ntfy alert sent to topic %s", topic)
    except (aiohttp.ClientError, asyncio.TimeoutError) as error:
        logging.error("ntfy alert failed (%s)", type(error).__name__)


async def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sites = read_sites()
    semaphore = asyncio.Semaphore(CONCURRENCY)
    timeout = aiohttp.ClientTimeout(total=TIMEOUT)
    connector = aiohttp.TCPConnector(
        ssl=ssl.create_default_context(cafile=certifi.where()),
        limit=CONCURRENCY,
    )
    previous = {}

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        while True:
            cycle_started = time.monotonic()
            results = await asyncio.gather(
                *(check_site(session, url, semaphore) for url, _ in sites)
            )
            for (url, topic), (status, error) in zip(sites, results):
                is_up = status is not None and 200 <= status < 400
                old_status = previous.get(url)
                if old_status is None or old_status != is_up:
                    state = "UP" if is_up else "DOWN"
                    details = f"HTTP {status}" if status is not None else error or "request failed"
                    logging.info("%s: %s (%s)", url, state, details) if is_up else logging.warning(
                        "%s: %s (%s)", url, state, details
                    )
                    if not is_up or old_status is False:
                        await send_alert(session, topic, f"{url} changed to {state}.\n{details}")
                previous[url] = is_up
            remaining = INTERVAL - (time.monotonic() - cycle_started)
            if remaining > 0:
                await asyncio.sleep(remaining)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logging.info("Monitor stopped")
    except (OSError, ValueError) as error:
        logging.error("Cannot start monitor: %s", error)
        raise SystemExit(2) from error

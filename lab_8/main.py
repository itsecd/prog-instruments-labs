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


def main():
    args = parse_args()
    sites = read_sites(args.csv)
    log.info("Loaded %d sites", len(sites))


if __name__ == "__main__":
    main()

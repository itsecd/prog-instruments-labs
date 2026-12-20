"""Asynchronous HTTP/HTTPS site checker with concurrency limit and CSV reports."""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlparse

import aiohttp

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CheckResult:
    url: str
    ok: bool
    status: int | None
    elapsed_ms: int | None
    error: str | None


def validate_url(raw_url: str) -> str:
    url = raw_url.strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid HTTP(S) URL: {raw_url!r}")
    if parsed.username or parsed.password:
        raise ValueError("URLs with credentials are not supported")
    return url


def read_urls(path: Path) -> list[str]:
    """Read a CSV with a required 'url' header."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "url" not in reader.fieldnames:
            raise ValueError("CSV must include a 'url' column")
        urls = [validate_url(row.get("url") or "") for row in reader]
    if not urls:
        raise ValueError("CSV has no URLs")
    return urls


async def check_one(
    session: aiohttp.ClientSession,
    url: str,
    semaphore: asyncio.Semaphore,
) -> CheckResult:
    """Check one URL without blocking other checks."""
    loop = asyncio.get_running_loop()
    async with semaphore:
        start = loop.time()
        try:
            async with session.get(url, allow_redirects=True) as response:
                # HEAD is intentionally not used: some servers reject it.
                await response.read()
                elapsed = round((loop.time() - start) * 1000)
                ok = 200 <= response.status < 400
                LOGGER.info("%s %s %d (%d ms)", "OK" if ok else "HTTP_ERROR", url, response.status, elapsed)
                return CheckResult(url, ok, response.status, elapsed, None)
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            elapsed = round((loop.time() - start) * 1000)
            LOGGER.warning("REQUEST_FAILED %s: %s", url, exc)
            return CheckResult(url, False, None, elapsed, type(exc).__name__)


async def check_all(
    urls: list[str], *, concurrency: int = 5, timeout_seconds: float = 10.0,
) -> list[CheckResult]:
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    semaphore = asyncio.Semaphore(concurrency)
    timeout = aiohttp.ClientTimeout(total=timeout_seconds)
    headers = {"Accept-Language": "ru-RU"}
    connector = aiohttp.TCPConnector(limit=concurrency)
    async with aiohttp.ClientSession(timeout=timeout, headers=headers, connector=connector) as session:
        tasks = [check_one(session, url, semaphore) for url in urls]
        return list(await asyncio.gather(*tasks))


def save_report(results: list[CheckResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as dest:
        json.dump([asdict(item) for item in results], dest, ensure_ascii=False, indent=2)


def summarize(results: list[CheckResult]) -> dict[str, int]:
    return {"total": len(results), "ok": sum(item.ok for item in results),
            "failed": sum(not item.ok for item in results)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Asynchronous HTTP URL checker")
    parser.add_argument("--input", type=Path, default=Path("lab_8/sites.csv"))
    parser.add_argument("--output", type=Path, default=Path("lab_8/results.json"))
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        urls = read_urls(args.input)
        results = asyncio.run(check_all(urls, concurrency=args.concurrency, timeout_seconds=args.timeout))
        save_report(results, args.output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(summarize(results), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

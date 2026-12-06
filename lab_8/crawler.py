import argparse
import asyncio
import csv
import gzip
import json
import ssl
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp

DEFAULT_CONCURRENCY = 1000
DEFAULT_TIMEOUT_SEC = 10.0
REQUEST_HEADERS = {"Accept-Language": "ru-RU"}


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Async HTTP/HTTPS domain metadata crawler"
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        default=base_dir / "sample_domains.csv",
        help="Path to CSV or CSV.GZ file with domains",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=base_dir / "domain_status.json",
        help="Path to output JSON file",
    )
    parser.add_argument(
        "--concurrency",
        "-c",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"Max concurrent connections (default: {DEFAULT_CONCURRENCY})",
    )
    parser.add_argument(
        "--timeout",
        "-t",
        type=float,
        default=DEFAULT_TIMEOUT_SEC,
        help=f"Request timeout in seconds (default: {DEFAULT_TIMEOUT_SEC})",
    )
    parser.add_argument(
        "--limit",
        "-l",
        type=int,
        default=None,
        help="Limit number of domains to crawl",
    )
    return parser.parse_args()


@dataclass
class ProtocolResult:
    status: int | None = None
    server: str | None = None
    content_length: int | None = None
    content_language: list[str] | None = None
    cookies: list[str] | None = None
    tls_status: str | None = None


def parse_content_language(header_values: list[str]) -> list[str]:
    languages: list[str] = []
    for raw in header_values:
        for item in raw.split(","):
            lang = item.strip()
            if lang and lang not in languages:
                languages.append(lang)
    return languages


async def fetch_endpoint(
    session: aiohttp.ClientSession,
    url: str,
    is_https: bool = False,
) -> ProtocolResult:
    try:
        async with session.get(
            url,
            headers=REQUEST_HEADERS,
            allow_redirects=False,
        ) as response:
            body = await response.read()
            languages = parse_content_language(
                response.headers.getall("Content-Language", [])
            )
            cookies = [
                f"{name}={morsel.value}" for name, morsel in response.cookies.items()
            ]
            return ProtocolResult(
                status=response.status,
                server=response.headers.get("Server"),
                content_length=len(body),
                content_language=languages,
                cookies=cookies,
                tls_status="Ok" if is_https else None,
            )
    except (aiohttp.ClientSSLError, ssl.SSLError) as exc:
        return ProtocolResult(
            content_language=[],
            cookies=[],
            tls_status=f"TLS error: {exc}" if is_https else None,
        )
    except TimeoutError:
        return ProtocolResult(
            content_language=[],
            cookies=[],
            tls_status="TLS/Connection error: Request timed out" if is_https else None,
        )
    except (aiohttp.ClientError, OSError, UnicodeError, ValueError) as exc:
        return ProtocolResult(
            content_language=[],
            cookies=[],
            tls_status=f"Connection error: {exc}" if is_https else None,
        )


async def check_domain(
    session: aiohttp.ClientSession,
    domain: str,
) -> dict[str, Any]:
    http_res = await fetch_endpoint(session, f"http://{domain}/", is_https=False)
    https_res = await fetch_endpoint(session, f"https://{domain}/", is_https=True)

    return {
        "domain": domain,
        "http_status": http_res.status,
        "http_server": http_res.server,
        "http_content_length": http_res.content_length,
        "http_content_language": http_res.content_language or [],
        "http_cookies": http_res.cookies or [],
        "https_status": https_res.status,
        "https_tls_status": https_res.tls_status,
        "https_server": https_res.server,
        "https_content_length": https_res.content_length,
        "https_content_language": https_res.content_language or [],
        "https_cookies": https_res.cookies or [],
    }


def load_domains(csv_path: Path, limit: int | None = None) -> list[str]:
    domains: list[str] = []
    opener = gzip.open if csv_path.suffix == ".gz" else open

    with opener(csv_path, mode="rt", encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        for row in reader:
            if not row:
                continue
            domain = row[-1].strip()
            if domain and "." in domain and " " not in domain:
                domains.append(domain)
                if limit is not None and len(domains) >= limit:
                    break

    return domains


async def _worker(
    queue: asyncio.Queue[str],
    session: aiohttp.ClientSession,
    results: list[dict[str, Any]],
    total: int,
) -> None:
    while True:
        domain = await queue.get()
        try:
            result = await check_domain(session, domain)
            results.append(result)
            done = len(results)
            if done % 250 == 0 or done == total:
                print(f"Processed {done}/{total} domains...", flush=True)
        except (
            aiohttp.ClientError,
            OSError,
            TimeoutError,
            UnicodeError,
            ValueError,
        ) as exc:
            print(f"Unexpected error for {domain}: {exc}", flush=True)
        finally:
            queue.task_done()


async def crawl_domains(
    domains: list[str],
    concurrency: int,
    timeout_sec: float,
) -> list[dict[str, Any]]:
    if not domains:
        return []

    if sys.platform.startswith("win") and concurrency > 150:
        print(
            "Windows SelectorEventLoop (512 FD limit): capping concurrency to 150...",
            flush=True,
        )
        concurrency = 150

    queue: asyncio.Queue[str] = asyncio.Queue()
    for domain in domains:
        queue.put_nowait(domain)

    resolver = aiohttp.AsyncResolver()
    connector = aiohttp.TCPConnector(
        limit=concurrency,
        ttl_dns_cache=300,
        resolver=resolver,
        happy_eyeballs_delay=None,
        force_close=True,
    )
    timeout = aiohttp.ClientTimeout(total=timeout_sec, connect=timeout_sec / 2)

    results: list[dict[str, Any]] = []
    num_workers = min(concurrency, len(domains))

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        workers = [
            asyncio.create_task(_worker(queue, session, results, len(domains)))
            for _ in range(num_workers)
        ]
        try:
            await queue.join()
        finally:
            for task in workers:
                task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

    await asyncio.sleep(0.5)
    return results


def main() -> None:
    if sys.platform.startswith("win"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    args = parse_args()
    domains = load_domains(args.input, limit=args.limit)
    print(
        f"Starting crawl of {len(domains)} domains "
        f"(concurrency={args.concurrency}, timeout={args.timeout}s)...",
        flush=True,
    )

    started = time.perf_counter()
    results = asyncio.run(
        crawl_domains(domains, concurrency=args.concurrency, timeout_sec=args.timeout)
    )
    elapsed = time.perf_counter() - started

    with args.output.open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    http_ok = sum(1 for item in results if item["http_status"] is not None)
    https_ok = sum(1 for item in results if item["https_tls_status"] == "Ok")
    print(
        f"Done in {elapsed:.2f}s! HTTP responded: {http_ok}/{len(results)}, "
        f"HTTPS TLS Ok: {https_ok}/{len(results)}"
    )
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()

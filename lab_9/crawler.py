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
from config_loader import AppConfig, load_config
from pydantic import ValidationError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Async HTTP/HTTPS domain metadata crawler"
    )
    parser.add_argument(
        "--env",
        "-e",
        choices=("dev", "prod"),
        default="dev",
        help="Configuration environment layer (default: dev)",
    )
    parser.add_argument(
        "--validate-config",
        action="store_true",
        help="Validate layered YAML config and exit without crawling",
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        default=None,
        help="Override input CSV/CSV.GZ path from config",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Override output JSON path from config",
    )
    parser.add_argument(
        "--limit",
        "-l",
        type=int,
        default=None,
        help="Override domain limit from config",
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
    config: AppConfig,
    is_https: bool = False,
) -> ProtocolResult:
    try:
        async with session.get(
            url,
            headers=config.http.headers,
            allow_redirects=config.crawler.allow_redirects,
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
    config: AppConfig,
) -> dict[str, Any]:
    http_res = await fetch_endpoint(
        session, f"http://{domain}/", config, is_https=False
    )
    https_res = await fetch_endpoint(
        session, f"https://{domain}/", config, is_https=True
    )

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
    config: AppConfig,
) -> None:
    while True:
        domain = await queue.get()
        try:
            result = await check_domain(session, domain, config)
            results.append(result)
            done = len(results)
            if done % config.logging.progress_step == 0 or done == total:
                print(f"Processed {done}/{total} domains...", flush=True)
        except (aiohttp.ClientError, OSError, ValueError, RuntimeError) as exc:
            print(f"Unexpected error for {domain}: {exc}", flush=True)
        finally:
            queue.task_done()


async def crawl_domains(
    domains: list[str],
    config: AppConfig,
) -> list[dict[str, Any]]:
    if not domains:
        return []

    concurrency = config.crawler.concurrency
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
        ttl_dns_cache=config.crawler.ttl_dns_cache,
        resolver=resolver,
        happy_eyeballs_delay=None,
        force_close=config.crawler.force_close,
    )
    timeout = aiohttp.ClientTimeout(
        total=config.crawler.timeout_sec,
        connect=config.crawler.connect_timeout_sec,
    )

    results: list[dict[str, Any]] = []
    num_workers = min(concurrency, len(domains))

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        workers = [
            asyncio.create_task(_worker(queue, session, results, len(domains), config))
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


def _resolve_path(path_str: str) -> Path:
    candidate = Path(path_str)
    if candidate.is_absolute():
        return candidate
    return Path(__file__).resolve().parent / candidate


def main() -> None:
    if sys.platform.startswith("win"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    args = parse_args()

    try:
        config = load_config(env=args.env)
    except ValidationError as exc:
        print("Config validation failed:", file=sys.stderr)
        for error in exc.errors():
            loc = " -> ".join(str(part) for part in error["loc"])
            print(f"  Field: {loc}\n  Error: {error['msg']}\n", file=sys.stderr)
        sys.exit(1)
    except (FileNotFoundError, TypeError, ValueError) as exc:
        print(f"Config loading error: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.validate_config:
        print(f"Config for env='{config.app.environment}' is valid!")
        print(config.model_dump_json(indent=2))
        return

    input_path = args.input or _resolve_path(config.paths.input_csv)
    output_path = args.output or _resolve_path(config.paths.output_json)
    limit = args.limit if args.limit is not None else config.crawler.limit

    domains = load_domains(input_path, limit=limit)
    print(
        f"[{config.app.environment}] Starting crawl of {len(domains)} domains "
        f"(concurrency={config.crawler.concurrency}, "
        f"timeout={config.crawler.timeout_sec}s, log_level={config.logging.level})...",
        flush=True,
    )

    started = time.perf_counter()
    results = asyncio.run(crawl_domains(domains, config))
    elapsed = time.perf_counter() - started

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    http_ok = sum(1 for item in results if item["http_status"] is not None)
    https_ok = sum(1 for item in results if item["https_tls_status"] == "Ok")
    print(
        f"Done in {elapsed:.2f}s! HTTP responded: {http_ok}/{len(results)}, "
        f"HTTPS TLS Ok: {https_ok}/{len(results)}"
    )
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()

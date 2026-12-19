from __future__ import annotations

import argparse
import asyncio
import csv
import gzip
import json
import logging
import ssl
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TextIO

import aiohttp
from multidict import CIMultiDictProxy

DEFAULT_DATASET_URL = (
    "https://raw.githubusercontent.com/xtrueman/network_programming/main/data/top-10k.csv.gz"
)
DEFAULT_OUTPUT_FILE = "domain_status"
DEFAULT_CONCURRENCY = 1000
DEFAULT_TIMEOUT = 10.0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("async_crawler")


@dataclass
class DomainResult:
    domain: str
    http_status: int | None = None
    http_server: str | None = None
    http_content_length: int | None = None
    http_content_language: list[str] = field(default_factory=list)
    http_cookies: list[str] = field(default_factory=list)
    https_tls_status: str = ""
    https_status: int | None = None
    https_server: str | None = None
    https_content_length: int | None = None
    https_content_language: list[str] = field(default_factory=list)
    https_cookies: list[str] = field(default_factory=list)


@dataclass
class FetchResult:
    status: int | None = None
    server: str | None = None
    content_length: int | None = None
    content_language: list[str] = field(default_factory=list)
    cookies: list[str] = field(default_factory=list)
    tls_status: str = ""


def parse_content_language(headers: CIMultiDictProxy[str]) -> list[str]:
    """Извлекает список языков из одного или нескольких заголовков Content-Language."""
    languages: list[str] = []
    for raw_value in headers.getall("Content-Language", []):
        for item in raw_value.split(","):
            cleaned = item.strip()
            if cleaned:
                languages.append(cleaned)
    return languages


def format_tls_error(exc: BaseException) -> str:
    """Форматирует ошибку TLS / соединения в читаемую строку."""
    if isinstance(exc, aiohttp.ClientConnectorCertificateError):
        return f"TLS Certificate Error: {exc.certificate_error}"
    if isinstance(exc, aiohttp.ClientConnectorSSLError):
        return f"TLS Handshake Error: {exc.os_error}"
    if isinstance(exc, (aiohttp.ClientSSLError, ssl.SSLError)):
        return f"TLS Error: {exc}"
    if isinstance(exc, asyncio.TimeoutError):
        return "Connection Error: Timeout"
    return f"Connection Error ({type(exc).__name__}): {exc}"


async def fetch_url(
    session: aiohttp.ClientSession,
    url: str,
    is_https: bool = False,
) -> FetchResult:
    """Выполняет один асинхронный GET-запрос и собирает метаданные ответа."""
    try:
        async with session.get(url, allow_redirects=False) as response:
            content_length = 0
            async for chunk in response.content.iter_chunked(65536):
                content_length += len(chunk)

            return FetchResult(
                status=response.status,
                server=response.headers.get("Server"),
                content_length=content_length,
                content_language=parse_content_language(response.headers),
                cookies=list(response.headers.getall("Set-Cookie", [])),
                tls_status="Ok" if is_https else "",
            )
    except Exception as exc:
        return FetchResult(
            tls_status=format_tls_error(exc) if is_https else "",
        )


async def crawl_domain(session: aiohttp.ClientSession, domain: str) -> DomainResult:
    """Последовательно опрашивает домен сначала по HTTP, затем по HTTPS."""
    http_res = await fetch_url(session, f"http://{domain}", is_https=False)
    https_res = await fetch_url(session, f"https://{domain}", is_https=True)

    return DomainResult(
        domain=domain,
        http_status=http_res.status,
        http_server=http_res.server,
        http_content_length=http_res.content_length,
        http_content_language=http_res.content_language,
        http_cookies=http_res.cookies,
        https_tls_status=https_res.tls_status,
        https_status=https_res.status,
        https_server=https_res.server,
        https_content_length=https_res.content_length,
        https_content_language=https_res.content_language,
        https_cookies=https_res.cookies,
    )


def _extract_domains_from_stream(stream: TextIO, limit: int | None) -> list[str]:
    domains: list[str] = []
    reader = csv.reader(stream)
    for row in reader:
        if not row:
            continue
        raw_domain = row[1] if len(row) >= 2 else row[0]
        domain = raw_domain.strip().lower()

        if not domain or domain in {"domain", "host", "url", "site"}:
            continue

        domain = domain.removeprefix("http://").removeprefix("https://").split("/")[0]
        if domain:
            domains.append(domain)
            if limit is not None and len(domains) >= limit:
                break
    return domains


def load_domains(path: Path, limit: int | None = None) -> list[str]:
    """Загружает список доменов из .csv или .csv.gz файла."""
    if path.suffix == ".gz":
        with gzip.open(path, mode="rt", encoding="utf-8", errors="ignore") as f:
            return _extract_domains_from_stream(f, limit)
    with path.open(mode="r", encoding="utf-8", errors="ignore") as f:
        return _extract_domains_from_stream(f, limit)


def save_results(path: Path, results: list[dict]) -> None:
    """Сохраняет собранные метаданные в JSON-файл."""
    with path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


async def download_dataset(url: str, destination: Path) -> None:
    """Асинхронно скачивает список доменов, если локальный файл не указан."""
    logger.info("Скачивание списка доменов из %s ...", url)
    timeout = aiohttp.ClientTimeout(total=60)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(url) as response:
            response.raise_for_status()
            data = await response.read()
    await asyncio.to_thread(destination.write_bytes, data)
    logger.info("Файл сохранён: %s (%d байт)", destination, len(data))


async def crawl_all(
    domains: list[str],
    concurrency: int = DEFAULT_CONCURRENCY,
    timeout_sec: float = DEFAULT_TIMEOUT,
) -> list[dict]:
    """Запускает пул асинхронных воркеров с ограничением на количество соединений."""
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    for domain in domains:
        queue.put_nowait(domain)

    worker_count = min(concurrency, len(domains)) if domains else 0
    for _ in range(worker_count):
        queue.put_nowait(None)

    results: list[dict] = []
    processed = 0
    total = len(domains)

    resolver = aiohttp.AsyncResolver()
    connector = aiohttp.TCPConnector(
        limit=concurrency,
        limit_per_host=0,
        resolver=resolver,
        ttl_dns_cache=300,
        enable_cleanup_closed=True,
        happy_eyeballs_delay=None,
    )
    timeout = aiohttp.ClientTimeout(
        total=timeout_sec,
        connect=min(5.0, timeout_sec),
        sock_read=min(5.0, timeout_sec),
    )
    headers = {
        "Accept-Language": "ru-RU",
        "User-Agent": "AsyncLabCrawler/1.0 (+https://github.com)",
    }

    async def worker(session: aiohttp.ClientSession) -> None:
        nonlocal processed
        while True:
            domain = await queue.get()
            if domain is None:
                queue.task_done()
                break
            try:
                result = await crawl_domain(session, domain)
                results.append(asdict(result))
                processed += 1
                if processed % 500 == 0 or processed == total:
                    logger.info("Обработано %d / %d доменов", processed, total)
            finally:
                queue.task_done()

    async with aiohttp.ClientSession(
        connector=connector,
        timeout=timeout,
        headers=headers,
        cookie_jar=aiohttp.DummyCookieJar(),
    ) as session:
        workers = [asyncio.create_task(worker(session)) for _ in range(worker_count)]
        await asyncio.gather(*workers)

    await asyncio.sleep(0.25)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Асинхронный HTTP/HTTPS-краулер метаданных сайтов."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path("top-10k.csv.gz"),
        help="Путь к .csv или .csv.gz со списком доменов (по умолчанию: top-10k.csv.gz)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(DEFAULT_OUTPUT_FILE),
        help="Выходной JSON-файл (по умолчанию: domain_status)",
    )
    parser.add_argument(
        "-c",
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help="Максимум одновременных соединений (по умолчанию: 1000)",
    )
    parser.add_argument(
        "-t",
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help="Таймаут одного запроса в секундах (по умолчанию: 10.0)",
    )
    parser.add_argument(
        "-l",
        "--limit",
        type=int,
        default=None,
        help="Ограничить количество доменов (удобно для быстрого теста)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Скачать top-10k.csv.gz с GitHub, если локального файла нет",
    )
    return parser.parse_args()


async def async_main() -> None:
    args = parse_args()

    if not args.input.exists():
        if args.download:
            await download_dataset(DEFAULT_DATASET_URL, args.input)
        else:
            logger.error(
                "Файл %s не найден. Передайте --download для автоматической загрузки "
                "или укажите путь через --input.",
                args.input,
            )
            sys.exit(1)

    domains = await asyncio.to_thread(load_domains, args.input, args.limit)
    logger.info(
        "Загружено %d доменов. Запуск краулера (concurrency=%d, timeout=%.1fs)...",
        len(domains),
        args.concurrency,
        args.timeout,
    )

    start_time = time.perf_counter()
    results = await crawl_all(
        domains=domains,
        concurrency=args.concurrency,
        timeout_sec=args.timeout,
    )
    elapsed = time.perf_counter() - start_time

    await asyncio.to_thread(save_results, args.output, results)
    logger.info(
        "Готово за %.2f сек. Результаты сохранены в %s",
        elapsed,
        args.output,
    )


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()

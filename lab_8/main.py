import argparse
import asyncio
import csv
import gzip
import json
import logging
import ssl
from pathlib import Path
from typing import Any, NamedTuple

import aiohttp

DEFAULT_CSV_PATH = Path("top-10k.csv.gz")
DEFAULT_OUTPUT_PATH = Path("domain_status.json")
DEFAULT_CONCURRENCY = 1000
DEFAULT_ACCEPT_LANGUAGE = "ru-RU"

REQUEST_TIMEOUT_SECONDS = 30.0
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36 Edg/158.0.0.0"
FOLLOW_REDIRECTS = True
VERIFY_SSL = True
JSON_INDENT = 2
PROGRESS_EVERY = 1000

logger = logging.getLogger("async_crawler")


class Config(NamedTuple):
    """Настройки, получаемые из командной строки"""

    csv_path: Path
    output_path: Path
    concurrency: int
    accept_language: str
    limit: int | None
    log_level: str


def build_arg_parser():
    """Собирает парсер аргументов командной строки"""
    parser = argparse.ArgumentParser(
        prog="async-crawler",
        description=(
            "Асинхронный краулер доменов "
            "Читает домены из CSV, делает HTTP и HTTPS запросы к главной "
            "странице и сохраняет метаданные в JSON."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-c",
        "--csv",
        dest="csv_path",
        type=Path,
        default=DEFAULT_CSV_PATH,
        help="Путь к CSV-файлу со списком доменов (.csv или .csv.gz).",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output_path",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Путь к итоговому JSON-файлу.",
    )
    parser.add_argument(
        "-n",
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help="Максимум одновременных соединений.",
    )
    parser.add_argument(
        "--accept-language",
        default=DEFAULT_ACCEPT_LANGUAGE,
        help="Значение заголовка Accept-Language.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Обработать только первые N доменов.",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Уровень логирования.",
    )
    return parser


def config_from_args(args) -> Config:
    """Валидирует аргументы и превращает их в Config"""
    if args.concurrency < 1:
        raise SystemExit("--concurrency должен быть >= 1")
    if args.limit is not None and args.limit < 0:
        raise SystemExit("--limit должен быть >= 0")
    return Config(
        csv_path=args.csv_path,
        output_path=args.output_path,
        concurrency=args.concurrency,
        accept_language=args.accept_language,
        limit=args.limit,
        log_level=args.log_level,
    )


def configure_logging(level: str) -> None:
    """Настраивает корневой логгер"""
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


def _open_csv(path: Path):
    """Открывает CSV-файл, распаковывая gzip"""
    if path.suffix == ".gz":
        return gzip.open(path, mode="rt", encoding="utf-8", newline="")
    return path.open(mode="r", encoding="utf-8", newline="")


def _sanitize_domain(raw: str) -> str:
    """Убирает схему и слэши, оставляя только хост"""
    domain = raw.strip()
    for prefix in ("http://", "https://"):
        if domain.lower().startswith(prefix):
            domain = domain[len(prefix) :]
    return domain.strip("/").strip()


def read_domains(config: Config) -> list[str]:
    """Читает список доменов из первого столбца CSV"""
    domains: list[str] = []
    with _open_csv(config.csv_path) as csv_file:
        reader = csv.reader(csv_file)
        for row in reader:
            if not row:
                continue
            domain = _sanitize_domain(row[0])
            if domain:
                domains.append(domain)
            if config.limit is not None and len(domains) >= config.limit:
                break
    logger.info("Загружено доменов: %d", len(domains))
    return domains


def _cookies_to_list(response: aiohttp.ClientResponse) -> list[str]:
    """Возвращает cookies в виде списка строк"""
    return [f"{name}={morsel.value}" for name, morsel in response.cookies.items()]


def _content_language_to_list(response: aiohttp.ClientResponse) -> list[str]:
    """Возвращает Content-Language в виде списка строк"""
    raw = response.headers.get("Content-Language")
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


async def _get_content_length(response: aiohttp.ClientResponse) -> int:
    """Длина тела ответа в байтах"""
    if response.content_length is not None:
        return response.content_length
    body = await response.read()
    return len(body)


def _make_request_headers(config: Config) -> dict[str, str]:
    """Формирует заголовки, отправляемые с каждым запросом"""
    return {
        "Accept-Language": config.accept_language,
        "User-Agent": USER_AGENT,
    }


def _empty_http_fields() -> dict[str, Any]:
    """Пустая заготовка для HTTP-полей при ошибке"""
    return {
        "http_status": None,
        "http_server": None,
        "http_content_length": None,
        "http_content_language": [],
        "http_cookies": [],
    }


def _empty_https_fields() -> dict[str, Any]:
    """Пустая заготовка для HTTPS-полей при ошибке"""
    return {
        "https_status": None,
        "https_server": None,
        "https_content_length": None,
        "https_content_language": [],
        "https_cookies": [],
    }


async def fetch_http(
    session: aiohttp.ClientSession,
    domain: str,
    config: Config,
) -> dict[str, Any]:
    """Выполняет HTTP-запрос к главной странице домена"""
    result = _empty_http_fields()
    url = f"http://{domain}/"
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS)

    try:
        async with session.get(
            url,
            headers=_make_request_headers(config),
            allow_redirects=FOLLOW_REDIRECTS,
            timeout=timeout,
        ) as response:
            result["http_status"] = response.status
            result["http_server"] = response.headers.get("Server")
            result["http_content_length"] = await _get_content_length(response)
            result["http_content_language"] = _content_language_to_list(response)
            result["http_cookies"] = _cookies_to_list(response)
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
        logger.debug("HTTP %s — ошибка: %s", domain, exc)

    return result


async def fetch_https(
    session: aiohttp.ClientSession,
    domain: str,
    config: Config,
) -> dict[str, Any]:
    """Выполняет HTTPS-запрос к главной странице домена"""
    result = _empty_https_fields()
    url = f"https://{domain}/"
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS)

    try:
        async with session.get(
            url,
            headers=_make_request_headers(config),
            allow_redirects=FOLLOW_REDIRECTS,
            timeout=timeout,
        ) as response:
            result["https_status"] = "Ok"
            result["https_server"] = response.headers.get("Server")
            result["https_content_length"] = await _get_content_length(response)
            result["https_content_language"] = _content_language_to_list(response)
            result["https_cookies"] = _cookies_to_list(response)
    except aiohttp.ClientConnectorCertificateError as exc:
        result["https_status"] = f"TLS certificate error: {exc}"
    except aiohttp.ClientConnectorSSLError as exc:
        result["https_status"] = f"TLS error: {exc}"
    except ssl.SSLError as exc:
        result["https_status"] = f"TLS error: {exc}"
    except asyncio.TimeoutError:
        result["https_status"] = "Timeout"
    except aiohttp.ClientConnectorError as exc:
        result["https_status"] = f"Connection error: {exc}"
    except aiohttp.ClientError as exc:
        result["https_status"] = f"HTTP client error: {exc}"
    except OSError as exc:
        result["https_status"] = f"OS error: {exc}"

    return result


async def process_domain(
    session: aiohttp.ClientSession,
    domain: str,
    semaphore: asyncio.Semaphore,
    config: Config,
    index: int,
) -> tuple[int, dict[str, Any]]:
    """Обрабатывает один домен и возвращает (index, результат)"""
    async with semaphore:
        http_result = await fetch_http(session, domain, config)
        https_result = await fetch_https(session, domain, config)

    combined = {"domain": domain}
    combined.update(http_result)
    combined.update(https_result)
    return index, combined


async def crawl(domains: list[str], config: Config) -> list[dict[str, Any]]:
    """Обходит домены и возвращает список результатов в исходном порядке"""
    connector = aiohttp.TCPConnector(
        limit=config.concurrency,
        ssl=None if VERIFY_SSL else False,
    )
    semaphore = asyncio.Semaphore(config.concurrency)
    results: list[dict[str, Any] | None] = [None] * len(domains)

    async with aiohttp.ClientSession(
        connector=connector,
        headers=_make_request_headers(config),
    ) as session:
        tasks = [
            asyncio.create_task(process_domain(session, domain, semaphore, config, idx))
            for idx, domain in enumerate(domains)
        ]

        completed = 0
        for coro in asyncio.as_completed(tasks):
            try:
                idx, item = await coro
            except Exception as exc:
                logger.error("Необработанное исключение: %r", exc)
                completed += 1
                continue

            results[idx] = item
            completed += 1

            if PROGRESS_EVERY and completed % PROGRESS_EVERY == 0:
                logger.info(
                    "Прогресс: %d/%d доменов обработано",
                    completed,
                    len(domains),
                )

    clean: list[dict[str, Any]] = []
    for idx, item in enumerate(results):
        if item is None:
            item = {
                "domain": domains[idx],
                **_empty_http_fields(),
                **_empty_https_fields(),
            }
        clean.append(item)
    return clean


async def run(config: Config) -> None:
    """Основная работа: чтение, обход, сохранение"""
    if not config.csv_path.exists():
        raise SystemExit(f"Файл {config.csv_path} не найден.")

    domains = read_domains(config)
    if not domains:
        logger.warning("Список доменов пуст.")
        return

    logger.info(
        "Начинаю обход %d доменов (concurrency=%d).",
        len(domains),
        config.concurrency,
    )

    results = await crawl(domains, config)

    config.output_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=JSON_INDENT),
        encoding="utf-8",
    )
    logger.info("Результаты сохранены в %s", config.output_path)


def main() -> None:
    """Точка входа"""
    parser = build_arg_parser()
    args = parser.parse_args()
    config = config_from_args(args)
    configure_logging(config.log_level)
    asyncio.run(run(config))


if __name__ == "__main__":
    main()

import asyncio
import aiohttp
import aiodns
import csv
import json
import ssl
from aiohttp.resolver import AsyncResolver
from aiohttp import ClientTimeout, TCPConnector


# Ограничение одновременных соединений — 1000 (как в задании)
CONCURRENT_LIMIT = 1000

# Заголовки, которые отправляем с каждым запросом
HEADERS = {
    "Accept-Language": "ru-RU",
    "User-Agent": "AsyncCrawler/1.0 (Lab8)",
}

# Таймаут на один запрос (секунды)
REQUEST_TIMEOUT = ClientTimeout(total=20, connect=10, sock_read=10)


async def fetch_url(session: aiohttp.ClientSession, url: str, is_https: bool = False) -> dict:
    """
    Выполняет один запрос и возвращает словарь с полями:
    status, server, content_length, content_language, cookies, error.
    Если запрос не удался — status=None, error содержит описание.
    """
    result = {
        "status": None,
        "server": None,
        "content_length": None,
        "content_language": [],
        "cookies": [],
        "error": None,
    }

    try:
        async with session.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT, allow_redirects=True) as resp:
            # Читаем тело, чтобы получить реальную длину
            body = await resp.read()

            result["status"] = resp.status
            result["server"] = resp.headers.get("Server")
            result["content_length"] = len(body)

            # Content-Language может содержать несколько языков через запятую
            lang_header = resp.headers.get("Content-Language", "")
            if lang_header:
                result["content_language"] = [lang.strip() for lang in lang_header.split(",") if lang.strip()]

            # Куки из ответа
            result["cookies"] = [f"{c.key}={c.value}" for c in resp.cookies.values()]

    except ssl.SSLError as e:
        # Специфичная ошибка TLS (для HTTPS)
        result["error"] = f"TLS error: {type(e).__name__}: {e}"
    except aiohttp.ClientConnectorCertificateError as e:
        result["error"] = f"Certificate error: {e}"
    except aiohttp.ClientError as e:
        result["error"] = f"Client error: {type(e).__name__}: {e}"
    except asyncio.TimeoutError:
        result["error"] = "Timeout"
    except Exception as e:
        result["error"] = f"Unexpected error: {type(e).__name__}: {e}"

    return result


async def process_domain(session: aiohttp.ClientSession, domain: str) -> dict:
    """Обрабатывает один домен: делает HTTP и HTTPS запросы, собирает итоговый словарь."""

    # HTTP запрос
    http_result = await fetch_url(session, f"http://{domain}/", is_https=False)

    # HTTPS запрос
    https_result = await fetch_url(session, f"https://{domain}/", is_https=True)

    # Для HTTPS поле https_status по заданию: "Ok" если соединение успешно, иначе текст ошибки TLS.
    # Если запрос дошёл до сервера (status не None) — считаем соединение успешным.
    if https_result["status"] is not None:
        https_status_field = "Ok"
    else:
        https_status_field = https_result["error"] if https_result["error"] else "Unknown error"

    return {
        "domain": domain,
        # HTTP поля
        "http_status": http_result["status"],
        "http_server": http_result["server"],
        "http_content_length": http_result["content_length"],
        "http_content_language": http_result["content_language"],
        "http_cookies": http_result["cookies"],
        # HTTPS поля
        "https_status": https_status_field,
        "https_server": https_result["server"],
        "https_content_length": https_result["content_length"],
        "https_content_language": https_result["content_language"],
        "https_cookies": https_result["cookies"],
    }


async def crawl_domains(domains: list[str], output_file: str = "domain_status"):
    """Основная корутина: создаёт сессию с асинхронным DNS и запускает обработку всех доменов."""

    # Асинхронный DNS-резолвер (aiodns)
    resolver = AsyncResolver(nameservers=["8.8.8.8", "1.1.1.1"])

    # Коннектор с лимитом 1000 одновременных соединений
    connector = TCPConnector(
        resolver=resolver,
        limit=CONCURRENT_LIMIT,
        limit_per_host=10,      # не более 10 соединений к одному хосту (разумно для краулера)
        ssl=False,              # проверку SSL отключаем, чтобы получать "Ok" даже при самоподписанных сертификатах
                                # (если нужна проверка — уберите ssl=False, но тогда ошибки TLS будут чаще)
    )

    async with aiohttp.ClientSession(connector=connector) as session:
        # Запускаем все задачи параллельно
        tasks = [asyncio.create_task(process_domain(session, d)) for d in domains]

        results = []
        # Обрабатываем по мере завершения, чтобы не держать всё в памяти при 10k доменов
        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
            print(f"Done: {result['domain']} (HTTP {result['http_status']}, HTTPS {result['https_status']})")

    # Сохраняем итоговый JSON
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nSaved {len(results)} records to {output_file}")


def load_domains_from_csv(csv_path: str) -> list[str]:
    """
    Загружает список доменов из CSV.
    Ожидается, что домен находится в первом столбце (без заголовка или с ним — попробуем определить).
    """
    domains = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            if not row:
                continue
            # Пропускаем возможный заголовок (если первая ячейка содержит "domain" или "url")
            if i == 0 and row[0].lower() in ("domain", "url", "domain_name", "сайт"):
                continue
            domains.append(row[0].strip())
    return domains


async def main():
    import sys

    if len(sys.argv) < 2:
        print("Usage: python async_crawler.py <domains.csv> [output_file]")
        print("Example: python async_crawler.py top-10k.csv domain_status")
        sys.exit(1)

    csv_path = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "domain_status"

    domains = load_domains_from_csv(csv_path)
    print(f"Loaded {len(domains)} domains from {csv_path}")

    # Для теста можно ограничить количество:
    # domains = domains[:50]

    await crawl_domains(domains, output_file)


if __name__ == "__main__":
    asyncio.run(main())
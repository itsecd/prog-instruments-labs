import asyncio
import csv
import gzip
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp

BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "domains.csv"
OUTPUT_FILE = BASE_DIR / "domain_status.json"

CONCURRENCY = 1000
TIMEOUT = aiohttp.ClientTimeout(total=15)
HEADERS = {"Accept-Language": "ru-RU"}


def read_domains(file_path: Path) -> List[str]:
    if file_path.suffix == ".gz":
        opener = gzip.open
    else:
        opener = open

    domains = []
    with opener(file_path, "rt", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            domain = row[0].strip()
            if domain:
                domains.append(domain)
    return domains


async def fetch_url(
    session: aiohttp.ClientSession,
    url: str,
    semaphore: asyncio.Semaphore,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "status": None,
        "server": None,
        "content_length": None,
        "content_language": [],
        "cookies": [],
        "tls_error": None,
    }

    async with semaphore:
        try:
            async with session.get(url, headers=HEADERS, allow_redirects=True) as resp:
                body = await resp.read()
                result["status"] = resp.status
                result["server"] = resp.headers.get("Server")
                result["content_length"] = len(body)
                lang = resp.headers.get("Content-Language")
                result["content_language"] = [lang] if lang else []
                result["cookies"] = [f"{k}={v}" for k, v in resp.cookies.items()]
        except aiohttp.ClientSSLError as exc:
            result["tls_error"] = str(exc)
        except Exception:
            pass

    return result


async def process_domain(
    session: aiohttp.ClientSession,
    domain: str,
    semaphore: asyncio.Semaphore,
) -> Dict[str, Any]:
    http_url = f"http://{domain}"
    https_url = f"https://{domain}"

    http_res, https_res = await asyncio.gather(
        fetch_url(session, http_url, semaphore),
        fetch_url(session, https_url, semaphore),
    )

    record = {
        "domain": domain,
        "http_status": http_res["status"],
        "http_server": http_res["server"],
        "http_content_length": http_res["content_length"],
        "http_content_language": http_res["content_language"],
        "http_cookies": http_res["cookies"],
        "https_status": "Ok" if https_res["status"] is not None else https_res["tls_error"],
        "https_server": https_res["server"],
        "https_content_length": https_res["content_length"],
        "https_content_language": https_res["content_language"],
        "https_cookies": https_res["cookies"],
    }
    return record


async def main() -> None:
    domains = read_domains(CSV_FILE)
    print(f"Доменов для обработки: {len(domains)}")

    semaphore = asyncio.Semaphore(CONCURRENCY)
    connector = aiohttp.TCPConnector(limit=CONCURRENCY, ssl=False)
    timeout = TIMEOUT

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        tasks = [process_domain(session, domain, semaphore) for domain in domains]
        results = await asyncio.gather(*tasks)

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Готово. Результат сохранён в {OUTPUT_FILE}")


if __name__ == "__main__":
    asyncio.run(main())
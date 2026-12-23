import asyncio
import csv
import gzip
import json
from pathlib import Path

import aiohttp
from omegaconf import OmegaConf

from config_loader import load_config

BASE_DIR = Path(__file__).resolve().parent


def read_domains(file_path: Path):
    opener = gzip.open if file_path.suffix == ".gz" else open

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


async def fetch_url(session, url, semaphore, headers):
    result = {
        "status": None,
        "server": None,
        "content_length": None,
        "content_language": [],
        "cookies": [],
        "tls_error": None,
    }

    async with semaphore:
        try:
            async with session.get(url, headers=headers, allow_redirects=True) as resp:
                body = await resp.read()
                result["status"] = resp.status
                result["server"] = resp.headers.get("Server")
                result["content_length"] = len(body)

                lang = resp.headers.get("Content-Language")
                if lang:
                    result["content_language"] = [lang]

                result["cookies"] = [f"{k}={v}" for k, v in resp.cookies.items()]

        except aiohttp.ClientSSLError as exc:
            result["tls_error"] = str(exc)
        except Exception:
            pass

    return result


async def process_domain(session, domain, semaphore, headers):
    http_url = f"http://{domain}"
    https_url = f"https://{domain}"

    http_res, https_res = await asyncio.gather(
        fetch_url(session, http_url, semaphore, headers),
        fetch_url(session, https_url, semaphore, headers),
    )

    return {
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


async def main():
    config = load_config()

    print(OmegaConf.to_yaml(config))

    input_file = BASE_DIR / config.crawler.input_file
    output_file = BASE_DIR / config.crawler.output_file

    domains = read_domains(input_file)
    print(f"Доменов для обработки: {len(domains)}")

    semaphore = asyncio.Semaphore(config.crawler.concurrency)
    timeout = aiohttp.ClientTimeout(total=config.crawler.timeout_seconds)
    headers = OmegaConf.to_container(config.crawler.headers, resolve=True)

    connector = aiohttp.TCPConnector(limit=config.crawler.concurrency, ssl=False)

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        tasks = [
            process_domain(session, domain, semaphore, headers)
            for domain in domains
        ]
        results = await asyncio.gather(*tasks)

    with output_file.open("w", encoding="utf-8") as out:
        json.dump(results, out, ensure_ascii=False, indent=2)

    print(f"Готово. Результат сохранён в {output_file}")


if __name__ == "__main__":
    asyncio.run(main())
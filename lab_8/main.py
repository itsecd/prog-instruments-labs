import asyncio
import json
from typing import Any

import aiohttp

MAX_CONNECTIONS = 1000

async def request(session: aiohttp.ClientSession, domain: str) -> dict[str, Any]:
    data = {
        "domain": domain,
        "http_status": None,
        "http_server": None,
        "http_content_length": None,
        "http_content_language": [],
        "http_cookies": [],

        "https_status": None,
        "https_server": None,
        "https_content_length": None,
        "https_content_language": [],
        "https_cookies": [],
    }
    try:
        response = await session.get(f'http://{domain}', allow_redirects=False, raise_for_status=False)
        data["http_status"] = response.status
        data["http_server"] = response.headers.get("Server")
        data["http_content_length"] = len(await response.read())
        content_lang = response.headers.get("Content-Language", default=None)
        data["http_content_language"] = [content_lang] if content_lang else []
        data["http_cookies"] = response.cookies
    except aiohttp.ClientSSLError as _:
        ...
    except aiohttp.ClientConnectorDNSError as _:
        ...
    except asyncio.TimeoutError as _:
        ...
    except Exception as e:
        print(domain, e)
    try:
        response = await session.get(f'https://{domain}', allow_redirects=False, raise_for_status=False)
        data["https_status"] = "Ok" if response.ok else response.status
        data["https_server"] = response.headers.get("Server")
        data["https_content_length"] = len(await response.read())
        content_lang = response.headers.get("Content-Language", default=None)
        data["https_content_language"] = [content_lang] if content_lang else []
        data["https_cookies"] = response.cookies
    except aiohttp.ClientSSLError as e:
        data["https_status"] = str(e)
    except aiohttp.ClientConnectorDNSError as _:
        ...
    except TimeoutError as _:
        ...
    except Exception as e:
        print(domain, e)
    return data


async def main(domains: list[str]) -> list[dict[str, Any]]:
    tasks = []
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(5), headers={"Accept-Language": "ru-RU"}, 
        connector=aiohttp.TCPConnector(limit=MAX_CONNECTIONS, use_dns_cache=False)
        ) as session:
        for domain in domains:
            tasks.append(request(session, domain))
        return await asyncio.gather(*tasks)


if __name__ == "__main__":
    domains = []
    with open("top-10k.csv", mode="r", encoding="utf-8") as f:
        domains = f.read().splitlines() 

    data = asyncio.run(main(domains))

    with open("domain_status.json", mode="w", encoding="utf-8") as f:
        json.dump(data, fp=f, indent=2)
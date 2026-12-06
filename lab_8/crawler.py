import csv
import gzip
import ssl
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp

REQUEST_HEADERS = {"Accept-Language": "ru-RU"}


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
                f"{name}={morsel.value}"
                for name, morsel in response.cookies.items()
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
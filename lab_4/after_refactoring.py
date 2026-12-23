"""After: decomposed, typed and testable monitoring helpers."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class SiteResult:
    url: str
    status: str
    status_code: int | None
    elapsed_ms: float
    body_size: int | None
    error: str | None = None


def request_site(url: str, timeout: float = 5.0) -> SiteResult:
    started = time.perf_counter()
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status_code = response.status
            body_size = len(response.read(4096))
            error = None
    except urllib.error.HTTPError as exc:
        status_code, body_size, error = exc.code, None, str(exc)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        status_code, body_size, error = None, None, str(exc)
    elapsed = (time.perf_counter() - started) * 1000
    is_up = status_code is not None and 200 <= status_code < 400
    return SiteResult(
        url=url,
        status="UP" if is_up else "DOWN",
        status_code=status_code,
        elapsed_ms=elapsed,
        body_size=body_size,
        error=error,
    )


def monitor_sites(urls: Iterable[str], timeout: float = 5.0) -> list[SiteResult]:
    return [request_site(url, timeout=timeout) for url in urls]


def write_report(results: Iterable[SiteResult], output: str | Path) -> None:
    payload = [asdict(result) for result in results]
    Path(output).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

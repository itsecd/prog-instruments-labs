"""Legacy monitor implementation before logging was introduced."""

from __future__ import annotations

import csv
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass
class LegacyTarget:
    name: str
    url: str
    expected_status: int = 200


@dataclass
class LegacyResult:
    name: str
    url: str
    status_code: int | None
    elapsed_ms: float
    ok: bool
    error: str | None = None


def read_targets(path: str | Path) -> list[LegacyTarget]:
    targets: list[LegacyTarget] = []
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            targets.append(
                LegacyTarget(
                    name=(row.get("name") or "").strip(),
                    url=(row.get("url") or "").strip(),
                )
            )
    return targets


def perform_request(target: LegacyTarget, timeout: float) -> LegacyResult:
    started = time.perf_counter()
    request = urllib.request.Request(
        target.url, headers={"User-Agent": "SitePulse/1.0"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status_code = response.status
        error = None
    except urllib.error.HTTPError as exc:
        status_code, error = exc.code, str(exc)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        status_code, error = None, str(exc)
    elapsed = (time.perf_counter() - started) * 1000
    return LegacyResult(
        name=target.name,
        url=target.url,
        status_code=status_code,
        elapsed_ms=elapsed,
        ok=status_code is not None and 200 <= status_code < 400,
        error=error,
    )


def perform_checks(
    targets: Iterable[LegacyTarget], timeout: float = 5.0
) -> list[LegacyResult]:
    results: list[LegacyResult] = []
    for target in targets:
        if not target.url:
            continue
        result = perform_request(target, timeout)
        results.append(result)
    return results


def serialize_results(results: Iterable[LegacyResult]) -> str:
    payload = [
        {
            "name": item.name,
            "url": item.url,
            "status_code": item.status_code,
            "elapsed_ms": round(item.elapsed_ms, 2),
            "ok": item.ok,
            "error": item.error,
        }
        for item in results
    ]
    return json.dumps(payload, ensure_ascii=False, indent=2)


def save_results(results: Iterable[LegacyResult], output: str | Path) -> None:
    Path(output).write_text(serialize_results(results) + "\n", encoding="utf-8")


def summarize(results: Iterable[LegacyResult]) -> dict[str, int]:
    items = list(results)
    return {
        "total": len(items),
        "available": sum(item.ok for item in items),
        "unavailable": sum(not item.ok for item in items),
    }


def run_monitor(
    targets_file: str | Path,
    output_file: str | Path,
    timeout: float = 5.0,
) -> dict[str, int]:
    targets = read_targets(targets_file)
    results = perform_checks(targets, timeout)
    save_results(results, output_file)
    return summarize(results)

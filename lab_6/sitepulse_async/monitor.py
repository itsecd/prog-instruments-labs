"""Async HTTP monitoring with bounded concurrency and Telegram alerts."""

from __future__ import annotations

import asyncio
import csv
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import aiohttp

from .core import CheckResult, Target

LOGGER = logging.getLogger("sitepulse.async")


def parse_targets(path: str | Path) -> list[Target]:
    """Read semicolon-separated name/url records and optional Telegram chat IDs."""
    targets: list[Target] = []
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=";")
        required = {"name", "url"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("CSV must contain name and url columns")
        for line_number, row in enumerate(reader, start=2):
            name = (row.get("name") or "").strip()
            url = (row.get("url") or "").strip()
            chat_id = (row.get("telegram_chat_id") or "").strip() or None
            if not name or not url.startswith(("http://", "https://")):
                raise ValueError(f"Invalid URL or name on line {line_number}")
            targets.append(Target(name=name, url=url, telegram_chat_id=chat_id))
    return targets


async def check_one(
    session: aiohttp.ClientSession,
    target: Target,
    semaphore: asyncio.Semaphore,
) -> CheckResult:
    """Perform one GET request while respecting the concurrency limit."""
    async with semaphore:
        started = time.perf_counter()
        try:
            async with session.get(target.url) as response:
                body = await response.read()
                elapsed = (time.perf_counter() - started) * 1000
                result = CheckResult(
                    target=target,
                    status_code=response.status,
                    response_time_ms=elapsed,
                    server=response.headers.get("Server"),
                    content_length=len(body),
                )
                LOGGER.info(
                    "checked name=%s status=%s latency_ms=%.2f",
                    target.name,
                    response.status,
                    elapsed,
                )
                return result
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            elapsed = (time.perf_counter() - started) * 1000
            LOGGER.warning("request failed name=%s error=%s", target.name, exc)
            return CheckResult(
                target=target,
                status_code=None,
                response_time_ms=elapsed,
                error=f"{type(exc).__name__}: {exc}",
            )


async def check_all(
    targets: Iterable[Target],
    timeout_seconds: float = 5.0,
    max_concurrency: int = 100,
) -> list[CheckResult]:
    """Check all targets concurrently, bounded by a semaphore."""
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be positive")
    timeout = aiohttp.ClientTimeout(total=timeout_seconds)
    connector = aiohttp.TCPConnector(limit=max_concurrency)
    headers = {"Accept-Language": "ru-RU", "User-Agent": "SitePulse/1.0"}
    semaphore = asyncio.Semaphore(max_concurrency)
    async with aiohttp.ClientSession(
        timeout=timeout, connector=connector, headers=headers
    ) as session:
        tasks = [check_one(session, target, semaphore) for target in targets]
        return await asyncio.gather(*tasks)


async def send_telegram_alert(
    chat_id: str,
    message: str,
    bot_token: str,
    timeout_seconds: float = 5.0,
) -> None:
    """Send a Telegram message asynchronously using the Bot API."""
    if not bot_token:
        raise ValueError("Telegram bot token is not configured")
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    timeout = aiohttp.ClientTimeout(total=timeout_seconds)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(
            url,
            json={"chat_id": chat_id, "text": message},
        ) as response:
            response.raise_for_status()
            payload = await response.json()
            if not payload.get("ok"):
                raise aiohttp.ClientError("Telegram API rejected the message")


async def monitor_periodically(
    targets: list[Target],
    interval_seconds: float,
    timeout_seconds: float,
    max_concurrency: int,
    output_path: str | Path,
    telegram_bot_token: str | None = None,
) -> None:
    """Run repeated checks, log availability transitions and notify contacts."""
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")

    previous: dict[str, bool] = {}
    output = Path(output_path)
    while True:
        results = await check_all(targets, timeout_seconds, max_concurrency)
        for result in results:
            current = result.is_available
            old = previous.get(result.target.url)
            if old is not None and old != current:
                LOGGER.warning(
                    "availability changed url=%s previous=%s current=%s",
                    result.target.url,
                    old,
                    current,
                )
                chat_id = result.target.telegram_chat_id
                if chat_id:
                    if telegram_bot_token:
                        state = "доступен" if current else "недоступен"
                        message = (
                            f"Изменение доступности сайта {result.target.name} "
                            f"({result.target.url}): теперь сайт {state}. "
                            f"HTTP status: {result.status_code}."
                        )
                        try:
                            await send_telegram_alert(
                                chat_id, message, telegram_bot_token,
                                timeout_seconds=timeout_seconds,
                            )
                            LOGGER.info("alert sent name=%s chat_id=%s", result.target.name, chat_id)
                        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
                            LOGGER.error("alert failed name=%s error=%s", result.target.name, exc)
                    else:
                        LOGGER.warning(
                            "Telegram alert skipped name=%s: TELEGRAM_BOT_TOKEN is not set",
                            result.target.name,
                        )
            previous[result.target.url] = current

        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                [asdict(result) for result in results],
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        LOGGER.info("monitor cycle finished targets=%d", len(results))
        await asyncio.sleep(interval_seconds)

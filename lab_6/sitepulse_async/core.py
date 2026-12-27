"""Domain models and status classification."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Target:
    """A website to monitor and its optional Telegram notification recipient."""

    name: str
    url: str
    telegram_chat_id: str | None = None


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Result of a single website availability check."""

    target: Target
    status_code: int | None
    response_time_ms: float
    server: str | None = None
    content_length: int | None = None
    error: str | None = None

    @property
    def is_available(self) -> bool:
        return self.status_code is not None and is_success_status(self.status_code)


def is_success_status(status_code: int) -> bool:
    """Treat 2xx and 3xx HTTP responses as reachable."""
    return 200 <= status_code < 400

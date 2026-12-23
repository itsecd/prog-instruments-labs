
"""Observable monitoring service with structured standard-library logging."""

from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path
from typing import Iterable

from lab_5.legacy_monitor import (
    LegacyResult,
    LegacyTarget,
    perform_request,
    read_targets,
    save_results,
    summarize,
)

LOGGER = logging.getLogger("sitepulse")

# Stores the latest availability status between monitoring batches.
_PREVIOUS_STATUS: dict[str, bool] = {}


def configure_logging(log_file: str | Path, level: int = logging.INFO) -> None:
    """Configure console and rotating-file handlers once."""
    LOGGER.setLevel(level)
    LOGGER.handlers.clear()
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s "
        "%(funcName)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    console = logging.StreamHandler()
    console.setFormatter(formatter)

    file_handler = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=1_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    LOGGER.addHandler(console)
    LOGGER.addHandler(file_handler)


def checked_results(
    targets: Iterable[LegacyTarget], timeout: float = 5.0
) -> list[LegacyResult]:
    """Check targets and log availability status changes."""
    results: list[LegacyResult] = []

    LOGGER.info("Starting monitoring batch")

    for target in targets:
        if not target.url:
            LOGGER.warning("Skipping target without URL: %s", target.name)
            continue

        LOGGER.info(
            "Checking target=%s url=%s",
            target.name,
            target.url,
        )

        result = perform_request(target, timeout)
        results.append(result)

        if result.ok:
            LOGGER.info(
                "Target available name=%s status=%s latency_ms=%.2f",
                target.name,
                result.status_code,
                result.elapsed_ms,
            )
        elif result.error:
            LOGGER.error(
                "Target check failed name=%s status=%s error=%s",
                target.name,
                result.status_code,
                result.error,
            )

        was_ok = _PREVIOUS_STATUS.get(target.url)

        if was_ok is not None and was_ok != result.ok:
            LOGGER.warning(
                "Availability changed url=%s previous=%s current=%s",
                target.url,
                was_ok,
                result.ok,
            )

        _PREVIOUS_STATUS[target.url] = result.ok

    summary = summarize(results)
    LOGGER.info("Monitoring batch completed summary=%s", summary)

    return results


def run_logged(
    targets_file: str | Path,
    output_file: str | Path,
    log_file: str | Path,
    timeout: float = 5.0,
) -> dict[str, int]:
    """Run monitoring, save results and return a summary."""
    configure_logging(log_file)

    LOGGER.info("Loading targets from %s", targets_file)

    targets = read_targets(targets_file)
    results = checked_results(targets, timeout)

    save_results(results, output_file)

    summary = summarize(results)

    LOGGER.info("Report saved to %s", output_file)

    return summary

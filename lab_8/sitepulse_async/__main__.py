"""Command-line entry point."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path

from .config import load_config
from .monitor import check_all, monitor_periodically, parse_targets


def main() -> None:
    parser = argparse.ArgumentParser(description="Async SitePulse monitor")
    parser.add_argument("--config", type=Path, default=Path("config/dev.yaml"))
    parser.add_argument("--once", action="store_true", help="Run one monitoring cycle")
    args = parser.parse_args()

    config = load_config(args.config)
    logging.basicConfig(
        level=getattr(logging, str(config.logging.level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    targets = parse_targets(config.monitor.targets_file)
    if args.once:
        results = asyncio.run(
            check_all(
                targets,
                timeout_seconds=float(config.monitor.timeout_seconds),
                max_concurrency=int(config.monitor.max_concurrency),
            )
        )
        for result in results:
            print(
                f"{result.target.name}: {result.status_code} "
                f"available={result.is_available} "
                f"latency_ms={result.response_time_ms:.2f}"
            )
    else:
        asyncio.run(
            monitor_periodically(
                targets,
                interval_seconds=float(config.monitor.interval_seconds),
                timeout_seconds=float(config.monitor.timeout_seconds),
                max_concurrency=int(config.monitor.max_concurrency),
                output_path=config.monitor.output_file,
                telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN"),
            )
        )


if __name__ == "__main__":
    main()

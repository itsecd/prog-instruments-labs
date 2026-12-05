#!/usr/bin/env python3
"""Asynchronous load tester for web sites.

It starts RPS requests per second evenly during the test time, waits for the
answers for wait_timeout seconds more and prints the aggregated results.

Example: python load_tester.py https://example.com/ --rps 100 --duration 10
"""

import argparse
import asyncio
import json
import logging
import ssl
import sys
import time

from http_client import ConnectionFailedError, InvalidUrlError, Target, fetch, parse_url
from stats import RequestResult, TestConfig, format_report, summarize

DEFAULT_MAX_CONNECTIONS = 1000

logger = logging.getLogger("load_tester")


async def send_request(
    target: Target,
    ssl_context: ssl.SSLContext | None,
    limiter: asyncio.Semaphore,
) -> RequestResult:
    """Make one request and describe its outcome, never raises."""
    async with limiter:
        started = time.perf_counter()
        try:
            response = await fetch(target, ssl_context)
        except ConnectionFailedError as error:
            logger.debug("connection error: %s", error)
            return RequestResult.connection_error(str(error))
        except Exception as error:  # a bug must not break the whole test
            logger.exception("unexpected error")
            return RequestResult.connection_error(f"{type(error).__name__}: {error}")
        elapsed_ms = (time.perf_counter() - started) * 1000
        return RequestResult.response(response.status, elapsed_ms)


async def run_test(
    config: TestConfig,
    ssl_context: ssl.SSLContext | None = None,
    max_connections: int = DEFAULT_MAX_CONNECTIONS,
) -> list[RequestResult]:
    """Run the test and return one result for every planned request."""
    target = parse_url(config.url)
    limiter = asyncio.Semaphore(max_connections)
    loop = asyncio.get_running_loop()
    logger.info(
        "start: %s, %d rps for %gs (%d requests)",
        config.url,
        config.rps,
        config.duration,
        config.total_requests,
    )

    started = loop.time()
    tasks: list[asyncio.Task[RequestResult]] = []
    for number in range(config.total_requests):
        # The moment of every request is computed from the start, so the
        # delays of the loop do not accumulate and the load stays even.
        delay = started + number / config.rps - loop.time()
        if delay > 0:
            await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(send_request(target, ssl_context, limiter)))

    deadline = started + config.duration + config.wait_timeout
    done, pending = await asyncio.wait(tasks, timeout=max(0.0, deadline - loop.time()))
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)
    logger.info("finished: %d completed in time, %d timed out", len(done), len(pending))

    # The results keep the order of the requests, a cancelled request is a timeout.
    return [
        task.result() if task in done else RequestResult.timeout() for task in tasks
    ]


def positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def positive_float(text: str) -> float:
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive number")
    return value


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Asynchronous HTTP load tester")
    parser.add_argument("url", help="tested URL, http:// or https://")
    parser.add_argument(
        "--rps", type=positive_int, default=10, help="requests per second"
    )
    parser.add_argument(
        "--duration", type=positive_float, default=10, help="test time, seconds"
    )
    parser.add_argument(
        "--wait-timeout",
        type=positive_float,
        default=5,
        help="how long to wait for answers after the test time, seconds",
    )
    parser.add_argument(
        "--max-connections",
        type=positive_int,
        default=DEFAULT_MAX_CONNECTIONS,
        help="limit of simultaneous connections",
    )
    parser.add_argument(
        "--insecure",
        action="store_true",
        help="do not check the TLS certificate (self-signed test servers)",
    )
    parser.add_argument("--json", metavar="FILE", help="also save the summary as JSON")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug messages")
    return parser.parse_args(argv)


def make_ssl_context(insecure: bool) -> ssl.SSLContext | None:
    if not insecure:
        return None
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context


def main(argv: list[str]) -> int:
    """Run the test from the command line, return the exit code."""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    config = TestConfig(args.url, args.rps, args.duration, args.wait_timeout)
    if config.total_requests < 1:
        print("error: rps * duration must give at least one request", file=sys.stderr)
        return 2
    try:
        results = asyncio.run(
            run_test(config, make_ssl_context(args.insecure), args.max_connections)
        )
    except InvalidUrlError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    summary = summarize(results)
    print(format_report(config, summary), end="")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2, ensure_ascii=False)
        logger.info("summary saved to %s", args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

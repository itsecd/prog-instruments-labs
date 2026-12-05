#!/usr/bin/env python3
"""Small asyncio HTTP server with controllable behaviour for testing the tester.

Paths:
    /                         200 and a short body
    /status/<code>            answer with the given status code
    /delay/<ms>               200 after a pause
    /hang                     never answers
    /chunked                  200 with a body sent in chunks
    /flaky?delay=<ms>&error=<p>
                              random pause up to delay ms, 500 with probability p
"""

import argparse
import asyncio
import contextlib
import logging
import random
import ssl
import sys
from collections.abc import AsyncIterator
from dataclasses import dataclass
from urllib.parse import parse_qs, urlsplit

logger = logging.getLogger("demo_server")

REASONS = {
    200: "OK",
    301: "Moved Permanently",
    404: "Not Found",
    500: "Internal Server Error",
}
BODY = b"hello from the demo server\n"
HANG_SECONDS = 3600


@dataclass(frozen=True)
class Plan:
    """What the server is going to do with one request."""

    status: int = 200
    delay: float = 0.0
    chunked: bool = False


def plan_for(path: str, rng: random.Random) -> Plan:
    """Choose the answer for a request path."""
    parts = urlsplit(path)
    segments = [s for s in parts.path.split("/") if s]
    query = parse_qs(parts.query)

    if segments[:1] == ["status"] and len(segments) == 2 and segments[1].isdigit():
        return Plan(status=int(segments[1]))
    if segments[:1] == ["delay"] and len(segments) == 2 and segments[1].isdigit():
        return Plan(delay=int(segments[1]) / 1000)
    if segments == ["hang"]:
        return Plan(delay=HANG_SECONDS)
    if segments == ["chunked"]:
        return Plan(chunked=True)
    if segments == ["flaky"]:
        max_delay = float(query.get("delay", ["0"])[0]) / 1000
        error_rate = float(query.get("error", ["0"])[0])
        status = 500 if rng.random() < error_rate else 200
        return Plan(status=status, delay=rng.uniform(0, max_delay))
    return Plan()


def build_response(plan: Plan) -> bytes:
    """Make the bytes of the answer."""
    reason = REASONS.get(plan.status, "Status")
    head = f"HTTP/1.1 {plan.status} {reason}\r\nConnection: close\r\n"
    if plan.chunked:
        chunks = b"".join(b"%x\r\n%s\r\n" % (len(BODY), BODY) for _ in range(3))
        return (
            (head + "Transfer-Encoding: chunked\r\n\r\n").encode()
            + chunks
            + b"0\r\n\r\n"
        )
    return (head + f"Content-Length: {len(BODY)}\r\n\r\n").encode() + BODY


def make_handler(rng: random.Random):
    async def handle(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            request_line = (await reader.readline()).decode("latin-1").split()
            while (await reader.readline()).strip():
                pass  # skip the request headers
            if len(request_line) >= 2:
                plan = plan_for(request_line[1], rng)
                await asyncio.sleep(plan.delay)
                writer.write(build_response(plan))
                await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            logger.debug("client went away")
        finally:
            writer.close()

    return handle


async def start_server(
    host: str = "127.0.0.1",
    port: int = 0,
    ssl_context: ssl.SSLContext | None = None,
    rng: random.Random | None = None,
) -> asyncio.Server:
    """Start the server, port 0 chooses a free port."""
    return await asyncio.start_server(
        make_handler(rng or random.Random()), host, port, ssl=ssl_context
    )


@contextlib.asynccontextmanager
async def running_server(rng: random.Random | None = None) -> AsyncIterator[str]:
    """Run the server on a free local port, yield its base URL."""
    server = await start_server(rng=rng)
    port = server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.close()
        server.close_clients()  # connections to /hang would block wait_closed
        await server.wait_closed()


async def serve(args: argparse.Namespace) -> None:
    context = None
    if args.cert:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(args.cert, args.key)
    server = await start_server(args.host, args.port, context)
    address = server.sockets[0].getsockname()
    logger.info("listening on %s:%s", address[0], address[1])
    async with server:
        await server.serve_forever()


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Demo HTTP server for the load tester")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--cert", help="certificate file, turns on HTTPS")
    parser.add_argument("--key", help="private key file for --cert")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(serve(args))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

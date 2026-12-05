"""Minimal asynchronous HTTP/1.1 client built on asyncio streams.

The load tester needs only the status line, a few headers and the size of the
body, so the client does not store the body and does not follow redirects.
"""

import asyncio
import contextlib
import ssl
from dataclasses import dataclass
from urllib.parse import urlsplit

USER_AGENT = "async-load-tester/1.0"
READ_CHUNK = 64 * 1024
MAX_HEADER_LINES = 200
DEFAULT_PORTS = {"http": 80, "https": 443}


class ConnectionFailedError(Exception):
    """The connection could not be established or broke before the response end."""


class InvalidUrlError(ValueError):
    """The URL cannot be used as a target of the test."""


@dataclass(frozen=True)
class Target:
    """Parsed address of the tested page."""

    host: str
    port: int
    path: str
    use_tls: bool

    @property
    def host_header(self) -> str:
        default_port = DEFAULT_PORTS["https" if self.use_tls else "http"]
        return self.host if self.port == default_port else f"{self.host}:{self.port}"


@dataclass(frozen=True)
class Response:
    """What is kept from a server response."""

    status: int
    headers: dict[str, str]
    body_size: int


def parse_url(url: str) -> Target:
    """Split an http(s) URL into the parts needed to open a connection."""
    parts = urlsplit(url)
    if parts.scheme not in DEFAULT_PORTS or not parts.hostname:
        raise InvalidUrlError(
            f"expected http:// or https:// URL with a host, got {url!r}"
        )
    try:
        port = parts.port or DEFAULT_PORTS[parts.scheme]
    except ValueError as error:
        raise InvalidUrlError(f"wrong port in {url!r}") from error
    path = parts.path or "/"
    if parts.query:
        path = f"{path}?{parts.query}"
    return Target(parts.hostname, port, path, parts.scheme == "https")


def build_request(target: Target) -> bytes:
    """Make the text of a GET request, the connection is closed after the answer."""
    lines = [
        f"GET {target.path} HTTP/1.1",
        f"Host: {target.host_header}",
        f"User-Agent: {USER_AGENT}",
        "Accept: */*",
        "Connection: close",
        "",
        "",
    ]
    return "\r\n".join(lines).encode("ascii")


async def read_head(reader: asyncio.StreamReader) -> tuple[int, dict[str, str]]:
    """Read the status line and the headers of a response."""
    status_line = (await reader.readline()).decode("latin-1").strip()
    parts = status_line.split(None, 2)
    if len(parts) < 2 or not parts[0].startswith("HTTP/") or not parts[1].isdigit():
        raise ConnectionFailedError(f"bad status line: {status_line[:80]!r}")

    headers: dict[str, str] = {}
    for _ in range(MAX_HEADER_LINES):
        line = (await reader.readline()).decode("latin-1").strip()
        if not line:
            return int(parts[1]), headers
        name, separator, value = line.partition(":")
        if separator:
            headers[name.strip().lower()] = value.strip()
    raise ConnectionFailedError("too many header lines")


async def skip_exactly(reader: asyncio.StreamReader, size: int) -> None:
    """Read and drop size bytes of the body."""
    while size > 0:
        chunk = await reader.read(min(size, READ_CHUNK))
        if not chunk:
            raise asyncio.IncompleteReadError(b"", size)
        size -= len(chunk)


async def read_chunked_body(reader: asyncio.StreamReader) -> int:
    """Read a body sent with Transfer-Encoding: chunked, return its size."""
    total = 0
    while True:
        size_line = (await reader.readline()).split(b";")[0].strip()
        size = int(size_line, 16)
        if size == 0:
            while (await reader.readline()).strip():
                pass  # trailer headers
            return total
        await skip_exactly(reader, size)
        await reader.readexactly(2)  # CRLF after the chunk
        total += size


async def read_body(reader: asyncio.StreamReader, headers: dict[str, str]) -> int:
    """Read the body in the way the headers say, return its size in bytes."""
    if headers.get("transfer-encoding", "").lower() == "chunked":
        return await read_chunked_body(reader)
    if "content-length" in headers:
        size = int(headers["content-length"])
        await skip_exactly(reader, size)
        return size
    total = 0
    while chunk := await reader.read(READ_CHUNK):
        total += len(chunk)
    return total


async def fetch(target: Target, ssl_context: ssl.SSLContext | None = None) -> Response:
    """Send one GET request and read the whole response.

    Raises ConnectionFailedError for any network, TLS or protocol problem. There is
    no timeout inside: the caller limits the time with asyncio.
    """
    if target.use_tls and ssl_context is None:
        ssl_context = ssl.create_default_context()
    try:
        reader, writer = await asyncio.open_connection(
            target.host,
            target.port,
            ssl=ssl_context if target.use_tls else None,
            server_hostname=target.host if target.use_tls else None,
        )
    except (OSError, ssl.SSLError) as error:
        raise ConnectionFailedError(f"{type(error).__name__}: {error}") from error

    try:
        writer.write(build_request(target))
        await writer.drain()
        status, headers = await read_head(reader)
        body_size = await read_body(reader, headers)
        return Response(status, headers, body_size)
    except (OSError, ssl.SSLError, asyncio.IncompleteReadError, ValueError) as error:
        raise ConnectionFailedError(f"{type(error).__name__}: {error}") from error
    finally:
        writer.close()
        with contextlib.suppress(OSError, ssl.SSLError):
            await writer.wait_closed()

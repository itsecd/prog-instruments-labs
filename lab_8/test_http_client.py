"""Unit tests for http_client, the server is the local demo server."""

import asyncio
import random

import pytest

import http_client
from demo_server import running_server
from http_client import ConnectionFailedError, InvalidUrlError, Target, parse_url


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://example.com", Target("example.com", 80, "/", False)),
        ("https://example.com/a/b", Target("example.com", 443, "/a/b", True)),
        ("http://localhost:8080/x?y=1", Target("localhost", 8080, "/x?y=1", False)),
        ("https://example.com?q=2", Target("example.com", 443, "/?q=2", True)),
    ],
)
def test_parse_url(url: str, expected: Target) -> None:
    assert parse_url(url) == expected


@pytest.mark.parametrize(
    "url", ["ftp://example.com", "example.com", "http://", "http://host:99999/"]
)
def test_parse_url_rejects_bad_urls(url: str) -> None:
    with pytest.raises(InvalidUrlError):
        parse_url(url)


def test_request_text() -> None:
    text = http_client.build_request(parse_url("http://localhost:8080/p?a=1")).decode()
    lines = text.split("\r\n")
    assert lines[0] == "GET /p?a=1 HTTP/1.1"
    assert "Host: localhost:8080" in lines
    assert "Connection: close" in lines
    assert text.endswith("\r\n\r\n")


def test_host_header_omits_default_port() -> None:
    assert parse_url("https://example.com/").host_header == "example.com"
    assert parse_url("https://example.com:444/").host_header == "example.com:444"


def fetch_from_demo(path: str) -> http_client.Response:
    async def scenario() -> http_client.Response:
        async with running_server(random.Random(1)) as base:
            return await http_client.fetch(parse_url(base + path))

    return asyncio.run(scenario())


def test_fetch_reads_status_headers_and_body_size() -> None:
    response = fetch_from_demo("/")
    assert response.status == 200
    assert response.headers["content-length"] == str(response.body_size)
    assert response.body_size > 0


@pytest.mark.parametrize("code", [301, 404, 500, 503])
def test_fetch_returns_any_status(code: int) -> None:
    assert fetch_from_demo(f"/status/{code}").status == code


def test_fetch_reads_chunked_body() -> None:
    plain = fetch_from_demo("/")
    chunked = fetch_from_demo("/chunked")
    assert chunked.headers["transfer-encoding"] == "chunked"
    assert chunked.body_size == 3 * plain.body_size


def test_fetch_to_closed_port_raises_connection_error() -> None:
    async def scenario() -> None:
        async with running_server() as base:
            closed = base  # the server stops when the block ends
        await http_client.fetch(parse_url(closed))

    with pytest.raises(ConnectionFailedError):
        asyncio.run(scenario())


async def serve_bytes(payload: bytes) -> tuple[asyncio.Server, str]:
    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        while (await reader.readline()).strip():
            pass
        writer.write(payload)
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/"


@pytest.mark.parametrize(
    "payload",
    [
        b"garbage\r\n\r\n",
        b"",
        b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nshort",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n",
    ],
    ids=["bad-status-line", "empty-answer", "truncated-body", "bad-chunk-size"],
)
def test_broken_answers_raise_connection_error(payload: bytes) -> None:
    async def scenario() -> None:
        server, url = await serve_bytes(payload)
        try:
            await http_client.fetch(parse_url(url))
        finally:
            server.close()
            await server.wait_closed()

    with pytest.raises(ConnectionFailedError):
        asyncio.run(scenario())


def test_body_without_length_is_read_until_close() -> None:
    async def scenario() -> http_client.Response:
        server, url = await serve_bytes(b"HTTP/1.0 200 OK\r\n\r\n12345")
        try:
            return await http_client.fetch(parse_url(url))
        finally:
            server.close()
            await server.wait_closed()

    assert asyncio.run(scenario()).body_size == 5

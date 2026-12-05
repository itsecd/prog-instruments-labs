"""Tests of the load tester against the local demo server."""

import asyncio
import json
import random
import time
from pathlib import Path

import pytest

import load_tester
from demo_server import running_server
from stats import KIND_CONNECTION, KIND_TIMEOUT, RequestResult, TestConfig


def run(path: str, rps: int, duration: float, wait: float, **kwargs):
    async def scenario() -> list[RequestResult]:
        async with running_server(random.Random(5)) as base:
            config = TestConfig(base + path, rps, duration, wait)
            return await load_tester.run_test(config, **kwargs)

    return asyncio.run(scenario())


def test_sends_planned_number_of_requests() -> None:
    results = run("/", rps=50, duration=1, wait=2)
    assert len(results) == 50
    assert all(r.is_success for r in results)


def test_requests_are_spread_over_the_test_time() -> None:
    started = time.perf_counter()
    run("/", rps=20, duration=1, wait=1)
    elapsed = time.perf_counter() - started
    assert 0.9 <= elapsed <= 1.6


def test_server_errors_are_counted() -> None:
    results = run("/status/503", rps=10, duration=1, wait=1)
    assert all(r.is_server_error for r in results)
    assert {r.status for r in results} == {503}


def test_response_time_includes_server_delay() -> None:
    results = run("/delay/100", rps=10, duration=1, wait=2)
    assert all(r.elapsed_ms is not None and r.elapsed_ms >= 90 for r in results)


def test_unanswered_requests_become_timeouts() -> None:
    started = time.perf_counter()
    results = run("/hang", rps=10, duration=1, wait=0.5)
    assert [r.kind for r in results] == [KIND_TIMEOUT] * 10
    assert time.perf_counter() - started < 3  # cancelled, not waited for an hour


def test_only_slow_requests_time_out() -> None:
    async def scenario() -> list[RequestResult]:
        async with running_server() as base:
            # 1 s pause with a 0.3 s wait: the first requests of the test are
            # answered during the test time, the last ones are cut off.
            config = TestConfig(base + "/delay/1000", 10, 1, 0.3)
            return await load_tester.run_test(config)

    kinds = [r.kind for r in asyncio.run(scenario())]
    assert kinds.count(KIND_TIMEOUT) > 0
    assert kinds.count("response") > 0


def test_connection_errors_are_counted() -> None:
    async def scenario() -> list[RequestResult]:
        async with running_server() as base:
            closed = base
        return await load_tester.run_test(TestConfig(closed, 10, 1, 1))

    results = asyncio.run(scenario())
    assert [r.kind for r in results] == [KIND_CONNECTION] * 10
    assert all(r.error for r in results)


def test_connection_limit_slows_requests_down() -> None:
    started = time.perf_counter()
    results = run("/delay/200", rps=10, duration=0.5, wait=5, max_connections=1)
    elapsed = time.perf_counter() - started
    assert len(results) == 5
    assert all(r.is_success for r in results)
    assert elapsed >= 1.0  # five requests of 0.2 s, one at a time


def test_main_prints_report_and_saves_json(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    summary_file = tmp_path / "summary.json"

    async def scenario() -> None:
        async with running_server() as base:
            args = [base + "/", "--rps", "10", "--duration", "1", "--json"]
            args.append(str(summary_file))
            await asyncio.to_thread(load_tester.main, args)

    asyncio.run(scenario())
    out = capsys.readouterr().out
    assert "Total requests sent:    10" in out
    assert "=== Status Code Distribution ===" in out
    assert json.loads(summary_file.read_text())["completed"] == 10


def test_main_rejects_wrong_url(capsys: pytest.CaptureFixture[str]) -> None:
    assert load_tester.main(["ftp://x/"]) == 2
    assert "error:" in capsys.readouterr().err


def test_main_rejects_empty_plan(capsys: pytest.CaptureFixture[str]) -> None:
    assert load_tester.main(["http://x/", "--rps", "1", "--duration", "0.1"]) == 2
    assert "at least one request" in capsys.readouterr().err


@pytest.mark.parametrize("option", ["--rps", "--duration", "--wait-timeout"])
def test_main_rejects_non_positive_numbers(option: str) -> None:
    with pytest.raises(SystemExit):
        load_tester.parse_args(["http://x/", option, "0"])

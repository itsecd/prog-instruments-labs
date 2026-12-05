"""Unit tests for stats."""

import pytest

from stats import (
    RequestResult,
    TestConfig,
    format_report,
    percentile,
    status_label,
    summarize,
)


def mixed_results() -> list[RequestResult]:
    return [
        RequestResult.response(200, 10),
        RequestResult.response(200, 20),
        RequestResult.response(301, 30),
        RequestResult.response(500, 40),
        RequestResult.timeout(),
        RequestResult.connection_error("refused"),
    ]


@pytest.mark.parametrize(
    ("percent", "expected"),
    [(0, 1), (50, 2.5), (100, 4), (25, 1.75)],
)
def test_percentile_interpolates(percent: float, expected: float) -> None:
    assert percentile([1, 2, 3, 4], percent) == pytest.approx(expected)


def test_percentile_of_single_value() -> None:
    assert percentile([7.0], 99) == 7.0


def test_percentile_of_empty_list_raises() -> None:
    with pytest.raises(ValueError):
        percentile([], 50)


@pytest.mark.parametrize(
    ("code", "label"),
    [(200, "200 OK"), (404, "404 Not Found"), (299, "299")],
)
def test_status_label(code: int, label: str) -> None:
    assert status_label(code) == label


def test_result_kinds() -> None:
    assert RequestResult.response(204, 1).is_success
    assert RequestResult.response(404, 1).is_success  # the server did answer
    assert RequestResult.response(503, 1).is_server_error
    assert not RequestResult.timeout().is_success
    assert not RequestResult.connection_error("x").is_success


def test_summarize_counts_every_kind() -> None:
    summary = summarize(mixed_results())
    assert summary["total"] == 6
    assert summary["completed"] == 3
    assert summary["failed"] == 3
    assert summary["timeouts"] == 1
    assert summary["connection_errors"] == 1
    assert summary["server_errors"] == 1
    assert summary["statuses"] == {"200": 2, "301": 1, "500": 1}


def test_summarize_response_times() -> None:
    times = summarize(mixed_results())["response_time_ms"]
    assert times["min"] == 10
    assert times["max"] == 40
    assert times["mean"] == pytest.approx(25)
    assert times["median"] == pytest.approx(25)
    assert times["p99"] == pytest.approx(39.7)


def test_summarize_without_responses_has_no_times() -> None:
    summary = summarize([RequestResult.timeout(), RequestResult.timeout()])
    assert summary["response_time_ms"] is None
    assert summary["timeouts"] == 2


def test_total_requests_is_rps_times_duration() -> None:
    assert TestConfig("http://x/", 100, 10, 5).total_requests == 1000
    assert TestConfig("http://x/", 3, 0.5, 5).total_requests == 2


def test_report_has_all_sections() -> None:
    config = TestConfig("http://example.com/", 100, 10, 5)
    report = format_report(config, summarize(mixed_results()))
    assert "Target URL: http://example.com/" in report
    assert "Test duration: 10s, RPS: 100 (total 1000 requests)" in report
    assert "Timeout for responses: 5s" in report
    assert "=== Request Summary ===" in report
    assert "- HTTP errors (5xx):    1" in report
    assert "=== Response Time (ms) ===" in report
    assert "Median: 25" in report
    assert "200 OK:" in report
    assert "500 Internal Server Error:" in report


def test_report_without_responses() -> None:
    config = TestConfig("http://example.com/", 1, 1, 1)
    report = format_report(config, summarize([RequestResult.timeout()]))
    assert "No responses received" in report
    assert "Timeouts:" in report

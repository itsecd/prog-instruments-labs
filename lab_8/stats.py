"""Results of the requests and their aggregation into a text report."""

import statistics
from collections import Counter
from dataclasses import dataclass
from http import HTTPStatus

PERCENTILES = (75, 90, 95, 99)
SERVER_ERROR_FROM = 500

KIND_RESPONSE = "response"
KIND_TIMEOUT = "timeout"
KIND_CONNECTION = "connection"


@dataclass(frozen=True)
class RequestResult:
    """Outcome of one request: a response, a timeout or a connection error."""

    kind: str
    elapsed_ms: float | None = None
    status: int | None = None
    error: str | None = None

    @classmethod
    def response(cls, status: int, elapsed_ms: float) -> "RequestResult":
        return cls(KIND_RESPONSE, elapsed_ms, status)

    @classmethod
    def timeout(cls) -> "RequestResult":
        return cls(KIND_TIMEOUT)

    @classmethod
    def connection_error(cls, error: str) -> "RequestResult":
        return cls(KIND_CONNECTION, error=error)

    @property
    def is_server_error(self) -> bool:
        return (
            self.kind == KIND_RESPONSE
            and self.status is not None
            and self.status >= SERVER_ERROR_FROM
        )

    @property
    def is_success(self) -> bool:
        return self.kind == KIND_RESPONSE and not self.is_server_error


@dataclass(frozen=True)
class TestConfig:
    """Parameters of one test run."""

    __test__ = False  # not a pytest test class, despite the name

    url: str
    rps: int
    duration: float
    wait_timeout: float

    @property
    def total_requests(self) -> int:
        return round(self.rps * self.duration)


def percentile(sorted_values: list[float], percent: float) -> float:
    """Percentile of an ascending list with linear interpolation."""
    if not sorted_values:
        raise ValueError("no values")
    position = (len(sorted_values) - 1) * percent / 100
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return (
        sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction
    )


def status_label(code: int) -> str:
    """Short name of an HTTP status for the distribution table."""
    try:
        return f"{code} {HTTPStatus(code).phrase}"
    except ValueError:
        return str(code)


def summarize(results: list[RequestResult]) -> dict:
    """Aggregate the results into numbers used by the report and the JSON file."""
    times = sorted(r.elapsed_ms for r in results if r.elapsed_ms is not None)
    kinds = Counter(r.kind for r in results)
    statuses = Counter(r.status for r in results if r.status is not None)

    summary: dict = {
        "total": len(results),
        "completed": sum(r.is_success for r in results),
        "failed": sum(not r.is_success for r in results),
        "timeouts": kinds[KIND_TIMEOUT],
        "connection_errors": kinds[KIND_CONNECTION],
        "server_errors": sum(r.is_server_error for r in results),
        "statuses": {str(code): count for code, count in sorted(statuses.items())},
        "response_time_ms": None,
    }
    if times:
        summary["response_time_ms"] = {
            "min": times[0],
            "max": times[-1],
            "mean": statistics.fmean(times),
            "median": statistics.median(times),
            **{f"p{p}": percentile(times, p) for p in PERCENTILES},
        }
    return summary


def format_report(config: TestConfig, summary: dict) -> str:
    """Make the text report in the format of the task."""
    lines = [
        f"Target URL: {config.url}",
        f"Test duration: {config.duration:g}s, RPS: {config.rps} "
        f"(total {config.total_requests} requests)",
        f"Timeout for responses: {config.wait_timeout:g}s",
        "",
        "=== Request Summary ===",
        f"Total requests sent:    {summary['total']}",
        f"Completed successfully: {summary['completed']}",
        f"Failed requests:        {summary['failed']}",
        f"- Timeout errors:       {summary['timeouts']}",
        f"- Connection errors:    {summary['connection_errors']}",
        f"- HTTP errors (5xx):    {summary['server_errors']}",
        "",
        "=== Response Time (ms) ===",
    ]
    times = summary["response_time_ms"]
    if times is None:
        lines.append("No responses received")
    else:
        lines += [
            f"Min:    {times['min']:.0f}",
            f"Max:    {times['max']:.0f}",
            f"Mean:   {times['mean']:.1f}",
            f"Median: {times['median']:.0f}",
            *(f"p{p}:".ljust(8) + f"{times[f'p{p}']:.0f}" for p in PERCENTILES),
        ]
    lines += ["", "=== Status Code Distribution ==="]
    for code, count in summary["statuses"].items():
        lines.append(f"{status_label(int(code)) + ':':<28}{count}")
    lines.append(f"{'Timeouts:':<28}{summary['timeouts']}")
    lines.append(f"{'Connection errors:':<28}{summary['connection_errors']}")
    return "\n".join(lines) + "\n"

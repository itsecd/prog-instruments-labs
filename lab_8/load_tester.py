import asyncio
import math
import statistics
from collections import Counter
from dataclasses import dataclass
from http import HTTPStatus
from typing import List, Optional

import aiohttp


@dataclass(frozen=True)
class RequestResult:
    """Результат одного HTTP-запроса."""

    status_code: Optional[int] = None
    response_time_ms: Optional[float] = None
    error_kind: Optional[str] = None
    error_message: Optional[str] = None


@dataclass(frozen=True)
class TestReport:
    """Все данные, необходимые для формирования отчёта."""

    target_url: str
    rps: int
    test_time: int
    wait_timeout: float
    total_sent: int
    results: List[RequestResult]


class LoadTester:
    """Асинхронный нагрузочный тестер с равномерной отправкой запросов."""

    def __init__(
        self,
        url: str,
        rps: int,
        test_time: int,
        wait_timeout: float,
    ) -> None:
        if rps <= 0:
            raise ValueError("RPS должен быть положительным числом")
        if test_time <= 0:
            raise ValueError("Время теста должно быть положительным числом")
        if wait_timeout < 0:
            raise ValueError("Таймаут ожидания не может быть отрицательным")

        self.url = url
        self.rps = rps
        self.test_time = test_time
        self.wait_timeout = wait_timeout

    async def _send_request(
        self,
        session: aiohttp.ClientSession,
    ) -> RequestResult:
        """Выполняет запрос и преобразует ошибки в элемент статистики."""
        loop = asyncio.get_running_loop()
        started_at = loop.time()

        try:
            async with session.get(self.url, allow_redirects=True) as response:
                await response.read()
                elapsed_ms = (loop.time() - started_at) * 1000
                return RequestResult(
                    status_code=response.status,
                    response_time_ms=elapsed_ms,
                )
        except asyncio.TimeoutError as error:
            return RequestResult(
                error_kind="timeout",
                error_message=str(error) or "Request timeout",
            )
        except aiohttp.ClientError as error:
            return RequestResult(
                error_kind="connection",
                error_message=f"{type(error).__name__}: {error}",
            )
        except Exception as error:
            return RequestResult(
                error_kind="other",
                error_message=f"{type(error).__name__}: {error}",
            )

    async def run(self) -> TestReport:
        """Запускает нагрузку и собирает результаты всех запросов."""
        total_requests = self.rps * self.test_time
        tasks = []
        results: List[RequestResult] = []

        timeout = aiohttp.ClientTimeout(total=None)
        connector = aiohttp.TCPConnector(limit=0)

        async with aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
        ) as session:
            loop = asyncio.get_running_loop()
            started_at = loop.time()

            for request_number in range(total_requests):
                scheduled_at = started_at + request_number / self.rps
                delay = scheduled_at - loop.time()
                if delay > 0:
                    await asyncio.sleep(delay)

                task = asyncio.create_task(self._send_request(session))
                tasks.append(task)

            done, pending = await asyncio.wait(
                tasks,
                timeout=self.wait_timeout,
            )

            for task in done:
                results.append(task.result())

            for task in pending:
                task.cancel()

            if pending:
                cancelled_results = await asyncio.gather(
                    *pending,
                    return_exceptions=True,
                )
                for result in cancelled_results:
                    if isinstance(result, RequestResult):
                        results.append(result)
                    else:
                        results.append(
                            RequestResult(
                                error_kind="timeout",
                                error_message="Response wait timeout",
                            )
                        )

        return TestReport(
            target_url=self.url,
            rps=self.rps,
            test_time=self.test_time,
            wait_timeout=self.wait_timeout,
            total_sent=len(tasks),
            results=results,
        )


def percentile(values: List[float], percent: float) -> float:
    """Возвращает ближайшее измеренное значение для заданного перцентиля."""
    if not values:
        raise ValueError("Нельзя вычислить перцентиль пустой выборки")

    ordered = sorted(values)
    index = math.ceil(len(ordered) * percent) - 1
    index = max(0, min(index, len(ordered) - 1))
    return ordered[index]


def _status_label(status_code: int) -> str:
    try:
        return f"{status_code} {HTTPStatus(status_code).phrase}"
    except ValueError:
        return str(status_code)


def print_report(report: TestReport) -> None:
    """Выводит агрегированные результаты нагрузочного тестирования."""
    successful = sum(
        result.status_code is not None and result.status_code < 400
        for result in report.results
    )
    timeouts = sum(
        result.error_kind == "timeout" for result in report.results
    )
    connection_errors = sum(
        result.error_kind == "connection" for result in report.results
    )
    other_errors = sum(
        result.error_kind == "other" for result in report.results
    )
    http_4xx = sum(
        result.status_code is not None and 400 <= result.status_code < 500
        for result in report.results
    )
    http_5xx = sum(
        result.status_code is not None and result.status_code >= 500
        for result in report.results
    )
    failed = report.total_sent - successful

    print(f"Target URL: {report.target_url}")
    print(
        f"Test duration: {report.test_time}s, RPS: {report.rps} "
        f"(total {report.total_sent} requests)"
    )
    print(f"Timeout for responses: {report.wait_timeout:g}s")

    print("\n=== Request Summary ===")
    print(f"Total requests sent:     {report.total_sent}")
    print(f"Completed successfully:  {successful}")
    print(f"Failed requests:         {failed}")
    print(f"- Timeout errors:        {timeouts}")
    print(f"- Connection errors:     {connection_errors}")
    print(f"- HTTP errors (4xx):     {http_4xx}")
    print(f"- HTTP errors (5xx):     {http_5xx}")
    print(f"- Other errors:          {other_errors}")

    response_times = [
        result.response_time_ms
        for result in report.results
        if result.response_time_ms is not None
    ]

    print("\n=== Response Time (ms) ===")
    if response_times:
        print(f"Min:     {min(response_times):.2f}")
        print(f"Max:     {max(response_times):.2f}")
        print(f"Mean:    {statistics.mean(response_times):.2f}")
        print(f"Median:  {statistics.median(response_times):.2f}")
        print(f"p75:     {percentile(response_times, 0.75):.2f}")
        print(f"p90:     {percentile(response_times, 0.90):.2f}")
        print(f"p95:     {percentile(response_times, 0.95):.2f}")
        print(f"p99:     {percentile(response_times, 0.99):.2f}")
    else:
        print("No completed HTTP responses.")

    print("\n=== Status Code Distribution ===")
    status_counts = Counter(
        result.status_code
        for result in report.results
        if result.status_code is not None
    )
    for status_code in sorted(status_counts):
        print(f"{_status_label(status_code)}: {status_counts[status_code]}")

    if timeouts:
        print(f"Timeouts: {timeouts}")
    if connection_errors:
        print(f"Connection errors: {connection_errors}")
    if other_errors:
        print(f"Other errors: {other_errors}")

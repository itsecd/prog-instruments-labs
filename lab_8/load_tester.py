import asyncio
import time
from collections import Counter

import aiohttp


class AsyncLoadTester:
    def __init__(self, target_url: str, rps: int, test_time: int, timeout: int = 5):
        self.target_url = target_url
        self.rps = rps
        self.test_time = test_time
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self.response_times: list[float] = []
        self.status_codes: Counter[str] = Counter()
        self.errors: Counter[str] = Counter()

    async def _fetch(self, session: aiohttp.ClientSession) -> None:
        start_time = time.perf_counter()
        try:
            async with session.get(self.target_url, timeout=self.timeout) as response:
                await response.read()
                elapsed = (time.perf_counter() - start_time) * 1000
                self.response_times.append(elapsed)
                self.status_codes[str(response.status)] += 1
        except TimeoutError:
            self.errors["Timeout errors"] += 1
        except aiohttp.ClientConnectorError:
            self.errors["Connection errors"] += 1
        except aiohttp.ClientError as e:
            self.errors[f"Client errors ({type(e).__name__})"] += 1

    async def run(self) -> None:
        print(f"Target URL: {self.target_url}")
        print(
            f"Test duration: {self.test_time}s, RPS: {self.rps} (total {self.rps * self.test_time} requests)"
        )
        print(f"Timeout for responses: {self.timeout.total}s\n")

        conn = aiohttp.TCPConnector(limit=1000)
        async with aiohttp.ClientSession(connector=conn) as session:
            tasks: list[asyncio.Task[None]] = []
            for _ in range(self.test_time):
                sec_start = time.perf_counter()
                for _ in range(self.rps):
                    tasks.append(asyncio.create_task(self._fetch(session)))

                elapsed = time.perf_counter() - sec_start
                sleep_time = max(0.0, 1.0 - elapsed)
                await asyncio.sleep(sleep_time)

            await asyncio.gather(*tasks)

        self._print_summary()

    def _print_summary(self) -> None:
        total_requests = len(self.response_times) + sum(self.errors.values())
        successful = len(self.response_times)
        failed = sum(self.errors.values())

        print("=== Request Summary ===")
        print(f"Total requests sent:   {total_requests}")
        print(f"Completed successfully:{successful}")
        print(f"Failed requests:       {failed}")
        for err_type, count in self.errors.items():
            print(f"- {err_type}: {count}")

        if self.response_times:
            times = sorted(self.response_times)
            n = len(times)

            def percentile(p: float) -> float:
                idx = int(p / 100.0 * n)
                return times[min(idx, n - 1)]

            print("\n=== Response Time (ms) ===")
            print(f"Min:    {min(times):.1f}")
            print(f"Max:    {max(times):.1f}")
            print(f"Mean:   {(sum(times) / n):.1f}")
            print(f"Median: {percentile(50):.1f}")
            print(f"p75:    {percentile(75):.1f}")
            print(f"p90:    {percentile(90):.1f}")
            print(f"p95:    {percentile(95):.1f}")

        print("\n=== Status Code Distribution ===")
        for code, count in sorted(self.status_codes.items()):
            print(f"{code} Status: {count}")


if __name__ == "__main__":
    tester = AsyncLoadTester(
        target_url="https://httpbin.org/get",
        rps=10,
        test_time=3,
        timeout=3,
    )
    asyncio.run(tester.run())

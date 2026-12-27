import asyncio
import unittest
from collections import Counter

from aiohttp import web

from load_tester import LoadTester, percentile


class LoadTesterTestCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.request_paths = Counter()

        async def handler(request: web.Request) -> web.Response:
            self.request_paths[request.path] += 1

            if request.path == "/slow":
                await asyncio.sleep(2)
            if request.path == "/error":
                return web.Response(status=500, text="Server error")

            return web.Response(text="OK")

        app = web.Application()
        app.router.add_get("/{path:.*}", handler)

        self.runner = web.AppRunner(app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await self.site.start()

        port = self.site._server.sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"

    async def asyncTearDown(self) -> None:
        await self.runner.cleanup()

    async def test_sends_exact_number_of_requests(self) -> None:
        tester = LoadTester(
            url=f"{self.base_url}/ok",
            rps=10,
            test_time=1,
            wait_timeout=1,
        )

        report = await tester.run()

        self.assertEqual(report.total_sent, 10)
        self.assertEqual(len(report.results), 10)
        self.assertEqual(self.request_paths["/ok"], 10)
        self.assertTrue(
            all(result.status_code == 200 for result in report.results)
        )
        self.assertTrue(
            all(result.response_time_ms is not None for result in report.results)
        )

    async def test_collects_http_errors(self) -> None:
        tester = LoadTester(
            url=f"{self.base_url}/error",
            rps=4,
            test_time=1,
            wait_timeout=1,
        )

        report = await tester.run()

        self.assertEqual(report.total_sent, 4)
        self.assertTrue(
            all(result.status_code == 500 for result in report.results)
        )
        self.assertTrue(
            all(result.error_kind is None for result in report.results)
        )

    async def test_marks_unfinished_requests_as_timeouts(self) -> None:
        tester = LoadTester(
            url=f"{self.base_url}/slow",
            rps=3,
            test_time=1,
            wait_timeout=0.05,
        )

        report = await tester.run()

        self.assertEqual(report.total_sent, 3)
        self.assertEqual(len(report.results), 3)
        self.assertTrue(
            all(result.error_kind == "timeout" for result in report.results)
        )

    def test_percentile_selects_nearest_rank(self) -> None:
        values = list(range(1, 101))
        self.assertEqual(percentile(values, 0.5), 50)
        self.assertEqual(percentile(values, 0.75), 75)
        self.assertEqual(percentile(values, 0.9), 90)
        self.assertEqual(percentile(values, 0.99), 99)


if __name__ == "__main__":
    unittest.main()

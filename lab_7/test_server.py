import asyncio
import json
import unittest
from contextlib import AsyncExitStack
from datetime import datetime

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

import main


class ServerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        main.clients.clear()

    async def test_date_delivered_to_each_client(self):
        async with serve(main.handler, "127.0.0.1", 0,
                         compression=main.COMPRESSION) as server:
            port = server.sockets[0].getsockname()[1]
            async with AsyncExitStack() as stack:
                clients = [await stack.enter_async_context(connect(
                    f"ws://127.0.0.1:{port}", proxy=None
                )) for _ in range(3)]
                await main.send_date_once()
                messages = await asyncio.wait_for(
                    asyncio.gather(*(client.recv() for client in clients)), 3
                )
                self.assertEqual(len(set(messages)), 1)
                for message in messages:
                    self.assertIsInstance(message, str)
                    data = json.loads(message)
                    self.assertEqual(set(data), {"type", "data"})
                    self.assertEqual(data["type"], "date")
                    datetime.strptime(data["data"], "%Y-%m-%d %H:%M:%S")
                for client in clients:
                    self.assertEqual(bool(client.protocol.extensions),
                                     main.COMPRESSION is not None)
        self.assertEqual(main.clients, set())

    async def test_disconnect_does_not_break_next_update(self):
        async with serve(main.handler, "127.0.0.1", 0,
                         compression=main.COMPRESSION) as server:
            port = server.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}", proxy=None) as active:
                closed = await connect(f"ws://127.0.0.1:{port}", proxy=None)
                await closed.close()
                await main.send_date_once()
                message = await asyncio.wait_for(active.recv(), 3)
                self.assertEqual(json.loads(message)["type"], "date")
        self.assertEqual(main.clients, set())

    async def test_no_clients(self):
        await main.send_date_once()
        self.assertEqual(main.clients, set())

    async def test_http_page(self):
        app = web.Application()
        app.router.add_get("/", main.index)
        async with TestClient(TestServer(app)) as client:
            response = await client.get("/")
            self.assertEqual(response.status, 200)
            self.assertIn('ws://localhost:8020', await response.text())


if __name__ == "__main__":
    unittest.main()

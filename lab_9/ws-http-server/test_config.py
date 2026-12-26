import asyncio
import json
import socket
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path

from aiohttp import ClientSession, ClientError
from omegaconf.errors import ConfigKeyError
from websockets.asyncio.client import connect

from config import load_config

ROOT = Path(__file__).resolve().parent


class ConfigTests(unittest.TestCase):
    def test_dev_inherits_base(self):
        config = load_config("dev")
        self.assertEqual(config.server.http_port, 7878)
        self.assertEqual(config.broadcast.interval, 0.5)
        self.assertEqual(config.broadcast.date_format, "%Y-%m-%d %H:%M:%S")

    def test_prod_inherits_base(self):
        config = load_config("prod")
        self.assertEqual(config.server.host, "0.0.0.0")
        self.assertEqual(config.server.http_port, 8080)
        self.assertEqual(config.server.websocket_port, 8081)
        self.assertEqual(config.broadcast.interval, 1.0)

    def test_cli_has_highest_priority(self):
        config = load_config("prod", ["server.http_port=9000"])
        self.assertEqual(config.server.http_port, 9000)
        self.assertEqual(config.server.websocket_port, 8081)

    def test_invalid_values_rejected(self):
        values = ["server.http_port=0", "server.http_port=65536",
                  "server.http_port=true", "server.http_port=abc",
                  "server.http_port=8020", "broadcast.interval=0",
                  "broadcast.interval=-1", "broadcast.interval=.nan",
                  "broadcast.interval=true", "broadcast.date_format=''",
                  "server.host=''", "broadcast.date_format=null"]
        for value in values:
            with self.subTest(value=value), self.assertRaises(ValueError):
                load_config("dev", [value])

    def test_unknown_key_rejected(self):
        with self.assertRaises(ConfigKeyError):
            load_config("dev", ["server.http_prt=9000"])

    def test_unknown_environment_rejected(self):
        with self.assertRaises(ValueError):
            load_config("staging")

    def test_show_config_from_other_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, str(ROOT / "main.py"), "--env", "prod",
                 "--show-config", "server.http_port=9000"],
                cwd=directory, text=True, capture_output=True, check=True,
            )
        self.assertIn("http_port: 9000", result.stdout)


class ServerTests(unittest.IsolatedAsyncioTestCase):
    async def check_server(self, environment):
        with ExitStack() as stack:
            sockets = [stack.enter_context(socket.socket()) for _ in range(2)]
            for sock in sockets:
                sock.bind(("127.0.0.1", 0))
            http_port, ws_port = [sock.getsockname()[1] for sock in sockets]
        with tempfile.TemporaryDirectory() as directory:
            process = subprocess.Popen(
                [sys.executable, str(ROOT / "main.py"), "--env", environment,
                 "server.host=127.0.0.1", f"server.http_port={http_port}",
                 f"server.websocket_port={ws_port}",
                 "broadcast.interval=0.05", "broadcast.date_format=LAB9"],
                cwd=directory, stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE, text=True,
            )
            try:
                async with ClientSession() as session:
                    for _ in range(100):
                        if process.poll() is not None:
                            self.fail(process.stderr.read())
                        try:
                            async with session.get(
                                f"http://127.0.0.1:{http_port}/config"
                            ) as response:
                                self.assertEqual(response.status, 200)
                                self.assertEqual(await response.json(),
                                                 {"websocket_port": ws_port})
                            break
                        except ClientError:
                            await asyncio.sleep(0.05)
                    else:
                        self.fail("Server did not start")
                    async with session.get(
                        f"http://127.0.0.1:{http_port}/"
                    ) as response:
                        self.assertEqual(response.status, 200)
                        self.assertIn('fetch("/config")', await response.text())
                async with connect(f"ws://127.0.0.1:{ws_port}") as websocket:
                    for _ in range(2):
                        message = await asyncio.wait_for(websocket.recv(), 2)
                        self.assertEqual(json.loads(message),
                                         {"type": "date", "data": "LAB9"})
            finally:
                process.terminate()
                try:
                    await asyncio.to_thread(process.wait, timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    await asyncio.to_thread(process.wait)
                process.stderr.close()

    async def test_dev_server(self):
        await self.check_server("dev")

    async def test_prod_server(self):
        await self.check_server("prod")


if __name__ == "__main__":
    unittest.main()

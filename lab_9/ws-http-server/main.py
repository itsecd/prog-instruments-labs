#!/usr/bin/env python3

import argparse
import asyncio
import json
from contextlib import suppress
from datetime import datetime
from pathlib import Path

from aiohttp import web
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from config import load_config

INDEX_PATH = Path(__file__).resolve().with_name("index.html")


async def send_date(clients, config):
    while True:
        now = datetime.now().strftime(config.broadcast.date_format)
        message = json.dumps({"type": "date", "data": now})
        for client in list(clients):
            try:
                await client.send(message)
            except ConnectionClosed:
                clients.discard(client)
        await asyncio.sleep(config.broadcast.interval)


async def index(request):
    return web.FileResponse(INDEX_PATH)


async def main(config):
    clients = set()

    async def handler(websocket):
        clients.add(websocket)
        try:
            await websocket.wait_closed()
        finally:
            clients.discard(websocket)

    async def client_config(request):
        return web.json_response({"websocket_port": config.server.websocket_port})

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/config", client_config)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        async with serve(handler, config.server.host,
                         config.server.websocket_port):
            site = web.TCPSite(runner, config.server.host,
                              config.server.http_port)
            await site.start()
            print(f"HTTP server: http://{config.server.host}:"
                  f"{config.server.http_port}")
            print(f"WebSocket port: {config.server.websocket_port}")
            sender = asyncio.create_task(send_date(clients, config))
            try:
                await asyncio.Future()
            finally:
                sender.cancel()
                with suppress(asyncio.CancelledError):
                    await sender
    finally:
        await runner.cleanup()


def run():
    parser = argparse.ArgumentParser(description="HTTP / WebSocket date server")
    parser.add_argument("--env", choices=("dev", "prod"), default="dev")
    parser.add_argument("--show-config", action="store_true")
    parser.add_argument("overrides", nargs="*", metavar="key=value")
    args = parser.parse_args()
    try:
        config = load_config(args.env, args.overrides)
    except (ValueError, OSError, OmegaConfBaseException) as error:
        parser.error(str(error))
    if args.show_config:
        print(OmegaConf.to_yaml(config))
        return
    try:
        asyncio.run(main(config))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    run()

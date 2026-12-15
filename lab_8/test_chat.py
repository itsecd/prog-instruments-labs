import asyncio
import unittest

from chat import Chat, HOST


class ChatTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.chat = Chat()
        self.server = await asyncio.start_server(self.chat.connect, HOST, 0, limit=4096)
        self.port = self.server.sockets[0].getsockname()[1]
        self.writers = []

    async def asyncTearDown(self):
        self.server.close()
        for writer in self.writers:
            writer.close()
            await writer.wait_closed()
        await self.server.wait_closed()

    async def read(self, reader):
        return (await asyncio.wait_for(reader.readline(), 2)).decode().strip()

    async def join(self, name):
        reader, writer = await asyncio.open_connection(HOST, self.port)
        self.writers.append(writer)
        self.assertEqual(await self.read(reader), "Введите имя:")
        writer.write((name + "\n").encode())
        await writer.drain()
        return reader, writer

    async def test_chat(self):
        a, first = await self.join("Влад")
        self.assertEqual(await self.read(a), "Влад входит в чат")
        b, second = await self.join("Маша")
        for reader in (a, b):
            self.assertEqual(await self.read(reader), "Маша входит в чат")
        first.write("Привет!\n".encode())
        for reader in (a, b):
            self.assertEqual(await self.read(reader), "Влад: Привет!")
        second.write(b"/exit\n")
        self.assertEqual(await self.read(a), "Маша выходит из чата")
        first.write(b"/users\n")
        self.assertEqual(await self.read(a), "Влад")

    async def test_duplicate_name(self):
        a, writer = await self.join("Ира")
        await self.read(a)
        b, _ = await self.join("Ира")
        self.assertEqual(await self.read(b), "Имя уже занято")
        writer.write(b"/users\n")
        self.assertEqual(await self.read(a), "Ира")

    async def test_blank_name(self):
        reader, _ = await self.join("  ")
        self.assertIn("Имя должно", await self.read(reader))

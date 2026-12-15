import asyncio
from contextlib import suppress

HOST = "127.0.0.1"
PORT = 8888


class Chat:
    def __init__(self):
        self.users = {}

    async def send(self, writer, message):
        try:
            writer.write((message + "\n").encode())
            await asyncio.wait_for(writer.drain(), timeout=3)
        except (ConnectionError, TimeoutError):
            writer.close()

    async def broadcast(self, message):
        await asyncio.gather(*(self.send(w, message) for w in self.users.values()))

    async def connect(self, reader, writer):
        name = None
        try:
            await self.send(writer, "Введите имя:")
            line = await asyncio.wait_for(reader.readline(), timeout=30)
            name = line.decode().strip()
            if not 1 <= len(name) <= 24 or not name.isprintable():
                await self.send(writer, "Имя должно содержать от 1 до 24 символов")
                return
            if name in self.users:
                await self.send(writer, "Имя уже занято")
                return

            self.users[name] = writer
            await self.broadcast(f"{name} входит в чат")
            while line := await reader.readline():
                message = line.decode().strip()
                if message == "/exit":
                    break
                if message == "/users":
                    await self.send(writer, ", ".join(self.users))
                elif message and message.isprintable():
                    await self.broadcast(f"{name}: {message}")
        except (ConnectionError, TimeoutError):
            pass
        except ValueError:
            await self.send(writer, "Слишком длинная строка или неверная кодировка")
        finally:
            # При совпадении имён нельзя отключать первого участника.
            if self.users.get(name) is writer:
                del self.users[name]
                await self.broadcast(f"{name} выходит из чата")
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()


async def main():
    chat = Chat()
    async with await asyncio.start_server(chat.connect, HOST, PORT, limit=4096) as server:
        print(f"Чат запущен на {HOST}:{PORT}")
        await server.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Сервер остановлен")

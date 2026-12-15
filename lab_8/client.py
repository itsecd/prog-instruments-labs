import asyncio
import threading

from chat import HOST, PORT


def read_input(loop, queue):
    # input блокирует поток, поэтому читаем клавиатуру отдельно.
    while True:
        try:
            message = input()
        except EOFError:
            message = "/exit"
        loop.call_soon_threadsafe(queue.put_nowait, message)
        if message.strip() == "/exit":
            return


async def send_messages(writer):
    queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    threading.Thread(target=read_input, args=(loop, queue), daemon=True).start()
    while True:
        message = await queue.get()
        writer.write((message + "\n").encode())
        await writer.drain()
        if message.strip() == "/exit":
            return


async def main():
    reader, writer = await asyncio.open_connection(HOST, PORT)
    sender = asyncio.create_task(send_messages(writer))
    try:
        while line := await reader.readline():
            print(line.decode().rstrip(), flush=True)
    finally:
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)
        writer.close()
        await writer.wait_closed()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except OSError:
        print("Нет связи с сервером")
    except KeyboardInterrupt:
        pass

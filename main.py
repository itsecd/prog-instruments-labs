import asyncio
import json
from getpass import getpass
from pathlib import Path
from time import perf_counter

from telethon import TelegramClient
from telethon.errors import RPCError


MESSAGE_LIMIT = 100
OUTPUT_FILE = Path("results.json")


async def search_chat(client, chat, keywords, semaphore):
    """Ищет ключевые слова среди последних сообщений одного чата."""
    async with semaphore:
        print(f"Начат поиск: {chat}")
        results = []
        async for message in client.iter_messages(chat, limit=MESSAGE_LIMIT):
            text = message.raw_text or ""
            matched = [word for word in keywords
                       if word.casefold() in text.casefold()]
            if matched:
                results.append({
                    "chat": chat,
                    "message_id": message.id,
                    "date": message.date.isoformat(),
                    "text": text,
                    "keywords": matched,
                })
        print(f"Поиск завершён: {chat}, найдено: {len(results)}")
        return results


async def search_all(client, chats, keywords):
    """Запускает поиск в нескольких чатах конкурентно."""
    semaphore = asyncio.Semaphore(3)
    results = await asyncio.gather(
        *(search_chat(client, chat, keywords, semaphore) for chat in chats),
        return_exceptions=True,
    )
    found = []
    for chat, result in zip(chats, results):
        if isinstance(result, BaseException):
            print(f"Ошибка при поиске в {chat}: {result}")
        else:
            found.extend(result)
    return found


def save_results(results):
    OUTPUT_FILE.write_text(
        json.dumps(results, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )


async def main():
    print("Поиск сообщений в Telegram")
    api_id_text = input("API ID: ").strip()
    if not api_id_text.isdigit() or int(api_id_text) <= 0:
        print("API ID должен быть положительным числом.")
        return
    api_id = int(api_id_text)
    api_hash = getpass("API Hash: ").strip()

    chats = list(dict.fromkeys(
        chat.strip() for chat in input(
            "Чаты (username через запятую, например @chat1,@chat2): "
        ).split(",") if chat.strip()
    ))
    keywords = list(dict.fromkeys(
        word.strip() for word in input(
            "Ключевые слова через запятую: "
        ).split(",") if word.strip()
    ))

    if not api_hash or not chats or not keywords:
        print("Заполните все поля.")
        return

    # Клиент подключается от имени обычного пользователя Telegram.
    async with TelegramClient("search_session", api_id, api_hash) as client:
        start = perf_counter()
        results = await search_all(client, chats, keywords)
        # Запись файла не блокирует цикл событий.
        await asyncio.to_thread(save_results, results)
        print(f"Всего найдено: {len(results)}")
        print(f"Результаты сохранены: {OUTPUT_FILE}")
        print(f"Время поиска и сохранения: {perf_counter() - start:.2f} с")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (RPCError, OSError, ValueError) as error:
        print(f"Ошибка: {error}")
    except KeyboardInterrupt:
        print("\nРабота завершена.")

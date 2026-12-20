import asyncio
from urllib.parse import quote
from html import unescape

import aiohttp

DICTIONARY_URL = "https://api.dictionaryapi.dev/api/v2/entries/en/"
TRANSLATION_URL = "https://api.mymemory.translated.net/get"
REQUEST_LIMIT = 3


async def lookup(session, word):
    """Получает первое определение английского слова."""
    url = DICTIONARY_URL + quote(word, safe="")
    try:
        async with session.get(url) as response:
            if response.status == 404:
                return "Слово не найдено."
            if response.status != 200:
                return f"Ошибка словаря: HTTP {response.status}."

            entries = await response.json()
            for entry in entries:
                for meaning in entry.get("meanings", []):
                    for definition in meaning.get("definitions", []):
                        if definition.get("definition"):
                            return definition["definition"]
            return "Определение отсутствует."
    except asyncio.TimeoutError:
        return "Словарь не успел ответить."
    except (aiohttp.ClientError, ValueError):
        return "Не удалось получить ответ словаря."


async def dictionary_mode():
    words = list(dict.fromkeys(
        input("Введите английские слова через пробел: ").lower().split()
    ))
    if not words:
        print("Вы не ввели ни одного слова.")
        return

    semaphore = asyncio.Semaphore(REQUEST_LIMIT)
    timeout = aiohttp.ClientTimeout(total=10)

    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def search_word(word):
            async with semaphore:
                return word, await lookup(session, word)

        tasks = [search_word(word) for word in words]
        print("\\nРезультаты поиска:")
        for index, completed in enumerate(asyncio.as_completed(tasks), start=1):
            word, result = await completed
            print(f"[{index}/{len(words)}] {word} — {result}")


async def translate(session, text, language_pair):
    """Переводит одну фразу через MyMemory API."""
    if len(text.encode("utf-8")) > 500:
        return "Фраза слишком длинная (максимум 500 байт)."

    params = {"q": text, "langpair": language_pair}
    try:
        async with session.get(TRANSLATION_URL, params=params) as response:
            response.raise_for_status()
            data = await response.json()

            if str(data.get("responseStatus")) != "200":
                details = data.get("responseDetails") or data.get("responseStatus")
                return f"Ошибка сервиса: {details}"

            translated = data.get("responseData", {}).get("translatedText")
            return unescape(translated) if translated else "Сервис не вернул перевод."
    except asyncio.TimeoutError:
        return "Время ожидания истекло."
    except aiohttp.ClientResponseError as error:
        return f"Ошибка ответа сервиса: HTTP {error.status}."
    except (aiohttp.ClientError, ValueError, KeyError, TypeError):
        return "Не удалось получить или прочитать перевод."


async def translation_mode(language_pair):
    line = input("Введите фразы через точку с запятой: ")
    phrases = [part.strip() for part in line.split(";") if part.strip()]
    if not phrases:
        print("Нет фраз для перевода.")
        return

    connector = aiohttp.TCPConnector(limit=REQUEST_LIMIT)
    timeout = aiohttp.ClientTimeout(total=15)
    async with aiohttp.ClientSession(
        connector=connector, timeout=timeout
    ) as session:
        results = await asyncio.gather(
            *(translate(session, phrase, language_pair) for phrase in phrases)
        )

    print("\\nРезультаты перевода:")
    for phrase, result in zip(phrases, results):
        print(f"{phrase} → {result}")


async def main():
    while True:
        print(
            "\\n=== Асинхронный словарь и переводчик ===\\n"
            "1 — Словарь (EN)\\n"
            "2 — Перевод EN → RU\\n"
            "3 — Перевод RU → EN\\n"
            "0 — Выход"
        )
        choice = input("Выберите режим: ").strip()

        if choice == "0":
            print("Работа программы завершена.")
            break
        elif choice == "1":
            await dictionary_mode()
        elif choice == "2":
            await translation_mode("en|ru")
        elif choice == "3":
            await translation_mode("ru|en")
        else:
            print("Введите число от 0 до 3.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\\nПрограмма остановлена пользователем.")

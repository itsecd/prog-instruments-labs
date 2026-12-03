import asyncio
from urllib.parse import quote
import aiohttp
from html import unescape

async def lookup(session, word):
    url = 'https://api.dictionaryapi.dev/api/v2/entries/en/' + quote(word, safe='')
    try:
        async with session.get(url) as response:
            if response.status == 404:
                return 'Слово не найдено.'
            if response.status != 200:
                return f'Ошибка словаря: HTTP {response.status}.'
            entries = await response.json()
            for entry in entries:
                for meaning in entry['meanings']:
                    for item in meaning['definitions']:
                        if item.get('definition'):
                            return item['definition']
            return 'Определение отсутствует.'
    except asyncio.TimeoutError:
        return 'Словарь не успел ответить.'
    except aiohttp.ClientError:
        return 'Не удалось получить ответ словаря.'

async def dictionary_mode():
    words = list(dict.fromkeys(input('Введите английские слова через пробел: ').lower().split()))
    if not words:
        print('Вы не ввели ни одного слова.')
        return

    timeout = aiohttp.ClientTimeout(total=10)
    slots = asyncio.Semaphore(3)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def search_word(word):
            async with slots:
                return word, await lookup(session, word)

        searches = [search_word(word) for word in words]
        for index, completed in enumerate(asyncio.as_completed(searches), start=1):
            word, result = await completed
            print(f'[{index}/{len(words)}] {word} — {result}')


async def translate(session, text, pair):
    if len(text.encode('utf-8')) > 500:
        return 'Фраза слишком длинная.'
    try:
        params = {'q': text, 'langpair': pair}
        async with session.get('https://api.mymemory.translated.net/get', params=params) as response:
            response.raise_for_status()
            data = await response.json()
            if str(data['responseStatus']) != '200':
                return f"Ошибка сервиса: {data.get('responseDetails') or data['responseStatus']}"
            return unescape(data['responseData']['translatedText'])
    except asyncio.TimeoutError:
        return 'Время ожидания истекло.'
    except aiohttp.ClientResponseError as error:
        return f'Ошибка ответа сервиса: HTTP {error.status}.'
    except aiohttp.ClientError:
        return 'Ошибка соединения.'
    except (KeyError, TypeError, ValueError):
        return 'Не удалось прочитать перевод.'


async def main():
    words = input('Введите английские слова через пробел: ').lower().split()
    if not words:
        print('Вы не ввели ни одного слова.')
        return

    timeout = aiohttp.ClientTimeout(total=10)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        results = await asyncio.gather(*(lookup(session, word) for word in words))

    for word, result in zip(words, results):
        print(f'{word} — {result}')


if __name__ == '__main__':
    asyncio.run(main())


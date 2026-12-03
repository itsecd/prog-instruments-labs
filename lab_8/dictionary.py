import asyncio
from urllib.parse import quote

import aiohttp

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


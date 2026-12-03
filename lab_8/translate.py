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

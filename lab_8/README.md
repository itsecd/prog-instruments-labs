# Async downloader

download_all fetches independent URLs concurrently with aiohttp and a semaphore. The limit prevents unbounded connection growth. Responses are checked and awaited together, so failures propagate to the caller.

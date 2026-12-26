"""Базовая версия извлечения MP3-ссылок из HTML каталога."""

from __future__ import annotations

from urllib.parse import urljoin

from bs4 import BeautifulSoup


def extract_mp3_urls(html: str) -> list[str]:
    """Базовый подход: построить DOM, собрать ссылки, затем убрать повторы."""
    soup = BeautifulSoup(html, "html.parser")
    urls: list[str] = []

    for audio_tag in soup.find_all("audio"):
        source = audio_tag.get("src")
        if isinstance(source, str) and source.endswith(".mp3"):
            urls.append(source)

    for link in soup.find_all("a", href=True):
        href = link.get("href")
        if isinstance(href, str) and href.endswith(".mp3") and "mixkit" in href:
            if not href.startswith("http"):
                href = urljoin("https://mixkit.co", href)
            urls.append(href)

    return list(dict.fromkeys(urls))

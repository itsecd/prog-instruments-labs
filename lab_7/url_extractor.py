"""Базовая версия извлечения MP3-ссылок из HTML каталога."""

from __future__ import annotations

from html.parser import HTMLParser
from urllib.parse import urljoin


class _CatalogTagParser(HTMLParser):
    """Сохраняет только целевые ссылки, не строя дерево всей страницы."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.urls: dict[str, None] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "audio":
            raw_url = attributes.get("src")
            if raw_url and raw_url.endswith(".mp3"):
                self.urls.setdefault(raw_url, None)
        elif tag == "a":
            raw_url = attributes.get("href")
            if raw_url and raw_url.endswith(".mp3") and "mixkit" in raw_url:
                normalized = (
                    raw_url
                    if raw_url.startswith("http")
                    else urljoin("https://mixkit.co", raw_url)
                )
                self.urls.setdefault(normalized, None)


def extract_mp3_urls(html: str) -> list[str]:
    """Оптимизированный потоковый разбор без создания полного дерева DOM."""
    parser = _CatalogTagParser()
    parser.feed(html)
    parser.close()
    return list(parser.urls)

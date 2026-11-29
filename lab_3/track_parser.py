"""Модуль парсинга музыкальных ссылок и метаданных с помощью регулярных выражений."""

import csv
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

# 1. Разбор команды пользователя: "<url> [опциональный альбом]"
MESSAGE_PATTERN = re.compile(r"^\s*(?P<url>https?://\S+)(?:\s+(?P<album>.+?))?\s*$")

# 2. Валидация ссылок YouTube (watch, shorts, youtu.be) и SoundCloud с извлечением ID
MEDIA_URL_PATTERN = re.compile(
    r"^https?://(?:www\.|m\.)?"
    r"(?:"
    r"(?:youtube\.com/(?:watch\?(?:[^#\s]*&)?v=|shorts/|embed/)|youtu\.be/)"
    r"(?P<yt_id>[A-Za-z0-9_-]{11})"
    r"|"
    r"soundcloud\.com/(?P<sc_artist>[a-z0-9_-]+)/(?P<sc_track>[a-z0-9_-]+)"
    r")(?:[?&#/].*)?$",
    re.IGNORECASE,
)

# 3. Разбор заголовка формата "Artist - Title (feat. Guest) [Version]"
TITLE_STRUCTURE_PATTERN = re.compile(
    r"^\s*(?P<artist>[^-]+?)\s+[-–—]\s+(?P<title>.+?)"
    r"(?:\s*[\(\[](?:feat\.?|ft\.?|при уч\.?)\s*(?P<feat>[^\)\]]+)[\)\]])?"
    r"(?:\s*\[(?P<version>[^\]]+)\])?\s*$",
    re.IGNORECASE,
)

# 4. Удаление типовых YouTube-тегов из названия трека
NOISE_TAGS_PATTERN = re.compile(
    r"\s*[\(\[]"
    r"(?:official\s*(?:music\s*)?video|official\s*audio|lyrics?|клип|премьера|hd|4k)"
    r"[\)\]]",
    re.IGNORECASE,
)

# 5. Извлечение альбома из описания (из кавычек или после метки Album / Альбом)
ALBUM_PATTERN = re.compile(
    r"(?:(?:album|альбом|из альбома)\s*[:—-]\s*[\"«]?([^\"»\n]+)[\"»]?|\"([^\"]{2,60})\")",
    re.IGNORECASE,
)

# 6. Поиск года релиза (1950–2029)
YEAR_PATTERN = re.compile(r"\b(?P<year>(?:19[5-9]\d|20[0-2]\d))\b")


@dataclass(frozen=True)
class ParsedTrack:
    """Структура распарсенных метаданных трека."""

    platform: str
    media_id: str
    url: str
    artist: str
    title: str
    featured_artists: str
    version: str
    album: str
    release_year: str


def parse_user_message(message_text: str) -> tuple[str, str | None]:
    """Извлекает URL и ручное название альбома из сообщения пользователя."""
    match = MESSAGE_PATTERN.match(message_text)
    if not match:
        raise ValueError("Сообщение должно начинаться с корректной HTTP/HTTPS ссылки.")
    return match.group("url"), match.group("album")


def parse_media_url(url: str) -> tuple[str, str]:
    """Определяет платформу (youtube / soundcloud) и идентификатор трека."""
    match = MEDIA_URL_PATTERN.match(url)
    if not match:
        raise ValueError(f"Неподдерживаемый формат ссылки: {url}")

    if match.group("yt_id"):
        return "youtube", match.group("yt_id")

    sc_id = f"{match.group('sc_artist')}/{match.group('sc_track')}"
    return "soundcloud", sc_id


def parse_track_metadata(
    raw_message: str,
    raw_title: str,
    description: str = "",
    fallback_artist: str = "Неизвестный артист",
) -> ParsedTrack:
    """Выполняет полный разбор сообщения, заголовка и описания трека."""
    url, manual_album = parse_user_message(raw_message)
    platform, media_id = parse_media_url(url)

    cleaned_title = NOISE_TAGS_PATTERN.sub("", raw_title).strip()
    title_match = TITLE_STRUCTURE_PATTERN.match(cleaned_title)

    if title_match:
        artist = title_match.group("artist").strip()
        title = title_match.group("title").strip()
        feat = (title_match.group("feat") or "").strip()
        version = (title_match.group("version") or "").strip()
    else:
        artist = fallback_artist.strip()
        title = cleaned_title
        feat = ""
        version = ""

    album = manual_album or ""
    if not album and description:
        album_match = ALBUM_PATTERN.search(description)
        if album_match:
            album = (album_match.group(1) or album_match.group(2) or "").strip()
    if not album:
        album = "Без альбома"

    year_match = YEAR_PATTERN.search(description) or YEAR_PATTERN.search(raw_title)
    release_year = year_match.group("year") if year_match else ""

    return ParsedTrack(
        platform=platform,
        media_id=media_id,
        url=url,
        artist=artist,
        title=title,
        featured_artists=feat,
        version=version,
        album=album,
        release_year=release_year,
    )


def export_tracks_to_csv(tracks: Iterable[ParsedTrack], output_path: Path) -> None:
    """Сохраняет коллекцию распарсенных треков в CSV-файл."""
    fieldnames = [
        "platform",
        "media_id",
        "url",
        "artist",
        "title",
        "featured_artists",
        "version",
        "album",
        "release_year",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for track in tracks:
            writer.writerow(asdict(track))


def main() -> None:
    """Демонстрационный прогон парсера на наборе тестовых записей."""
    sample_inputs = [
        (
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "OG Buda - Дофамин (feat. 163ONMYNECK) [Slowed] (Official Video)",
            'Provided to YouTube by Universal Music\n"FREERIO 2"\n℗ 2022',
        ),
        (
            "https://youtu.be/9bZkp7q19f0 Мой плейлист",
            "Miyagi & Эндшпиль - I Got Love (Official Audio)",
            "Альбом: Hajime, Pt. 2 (2016)",
        ),
        (
            "https://soundcloud.com/saluki/og-buda-feat",
            "SALUKI - ОГНЕЙ (ft. OG Buda)",
            "Release date: 2023",
        ),
    ]

    parsed = [
        parse_track_metadata(msg, title, desc) for msg, title, desc in sample_inputs
    ]
    output_csv = Path(__file__).parent / "parsed_tracks.csv"
    export_tracks_to_csv(parsed, output_csv)
    print(f"Успешно экспортировано треков: {len(parsed)} -> {output_csv}")


if __name__ == "__main__":
    main()

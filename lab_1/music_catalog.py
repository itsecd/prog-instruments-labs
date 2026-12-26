"""Typed helpers for indexing the music downloader's CSV annotations."""

from __future__ import annotations

import argparse
import csv
import os
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlparse

CSV_FIELDS = ("genre", "url", "filename", "duration")
SAFE_PART = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True, slots=True)
class Track:
    """One indexed audio file from the source downloader."""

    genre: str
    url: str
    filename: str
    duration_seconds: int


def parse_duration(value: str) -> int:
    """Convert the source project's ``minutes:seconds`` value to seconds."""
    parts = value.strip().split(":")
    if len(parts) != 2 or not all(part.isdecimal() for part in parts):
        raise ValueError(f"Некорректная длительность: {value!r}")
    minutes, seconds = (int(part) for part in parts)
    if seconds >= 60:
        raise ValueError(f"Секунды должны быть меньше 60: {value!r}")
    return minutes * 60 + seconds


def format_duration(seconds: int) -> str:
    """Format non-negative seconds as ``minutes:seconds``."""
    if seconds < 0:
        raise ValueError("Длительность не может быть отрицательной")
    minutes, remainder = divmod(seconds, 60)
    return f"{minutes}:{remainder:02d}"


def safe_filename(url: str, genre: str, index: int) -> str:
    """Create a portable filename from a source URL and category."""
    if index < 1:
        raise ValueError("Индекс файла начинается с 1")
    source_name = Path(urlparse(url).path).name or "track.mp3"
    safe_genre = SAFE_PART.sub("_", genre).strip("._-") or "unknown"
    safe_name = SAFE_PART.sub("_", source_name).strip("._-") or "track.mp3"
    return f"{safe_genre}_{index:03d}_{safe_name}"


def read_catalog(path: Path) -> Iterator[Track]:
    """Yield validated rows from a music annotation CSV file."""
    with path.open(encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None or not set(CSV_FIELDS).issubset(reader.fieldnames):
            raise ValueError(f"CSV должен содержать колонки: {', '.join(CSV_FIELDS)}")
        for line_number, row in enumerate(reader, start=2):
            try:
                genre = row["genre"].strip()
                url = row["url"].strip()
                filename = row["filename"].strip()
                duration = parse_duration(row["duration"])
            except (AttributeError, KeyError, ValueError) as error:
                raise ValueError(f"Ошибка в строке {line_number}: {error}") from error
            if not genre or not url or not filename:
                raise ValueError(
                    f"В строке {line_number} есть пустое обязательное поле"
                )
            yield Track(genre, url, filename, duration)


def write_catalog(records: Iterable[Track], path: Path) -> int:
    """Write a complete catalog atomically and return the row count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    row_count = 0
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            writer = csv.DictWriter(temp_file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for record in records:
                writer.writerow(
                    {
                        "genre": record.genre,
                        "url": record.url,
                        "filename": record.filename,
                        "duration": format_duration(record.duration_seconds),
                    }
                )
                row_count += 1
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return row_count


def main() -> None:
    """Normalize a downloaded catalog and report the number of records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Исходный CSV с аннотациями")
    parser.add_argument("destination", type=Path, help="Нормализованный CSV")
    args = parser.parse_args()
    count = write_catalog(read_catalog(args.source), args.destination)
    print(f"Записано строк: {count}")


if __name__ == "__main__":
    main()

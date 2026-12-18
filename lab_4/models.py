from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

COL_ABSOLUTE_PATH = "Absolute Path"
COL_RELATIVE_PATH = "Relative Path"
ANNOTATION_HEADERS = (COL_ABSOLUTE_PATH, COL_RELATIVE_PATH)


@dataclass(frozen=True)
class AudioRecord:
    """Метаданные скачанного аудиофайла."""

    absolute_path: Path
    relative_path: Path

    def to_csv_row(self) -> tuple[str, str]:
        """Преобразует запись в кортеж строк для сохранения в CSV."""
        return (str(self.absolute_path), str(self.relative_path))


@dataclass(frozen=True)
class ScraperConfig:
    """Конфигурация парсера аудиофайлов Mixkit."""

    base_url: str = "https://mixkit.co/free-stock-music/instrument/piano/"
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
    page_timeout: float = 10.0
    download_timeout: float = 15.0
    chunk_size: int = 8192
    player_attr_name: str = "data-test-id"
    player_attr_value: str = "audio-player"
    audio_url_attr: str = "data-audio-player-preview-url-value"
    filename_template: str = "track_{index}.mp3"

    @property
    def headers(self) -> dict[str, str]:
        return {"User-Agent": self.user_agent}
"""Сервис обработки заявок на загрузку и синхронизацию треков Songxter."""

import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from logger_setup import setup_logging

logger = logging.getLogger("songxter.sync")

URL_PATTERN = re.compile(
    r"^https?://(?:www\.|m\.)?(?:youtube\.com/watch\?v=|youtu\.be/|soundcloud\.com/)"
    r"(?P<media_id>[A-Za-z0-9_/-]{5,60})(?:[?&#].*)?$",
    re.IGNORECASE,
)
TITLE_PATTERN = re.compile(r"^\s*(?P<artist>[^-]+?)\s+[-–—]\s+(?P<title>.+?)\s*$")


@dataclass
class TrackTask:
    """Входящая задача на добавление трека от пользователя."""

    user_id: int
    raw_message: str
    raw_title: str
    cover_url: str | None = None


@dataclass
class SyncedTrack:
    """Результат обработки и сохранения трека."""

    media_id: str
    artist: str
    title: str
    album: str
    audio_path: str
    synced_at: int


class StorageClient:
    """Клиент отправки метаданных трека в удалённое хранилище."""

    def __init__(self, endpoint_url: str, api_token: str, dry_run: bool = True) -> None:
        self.endpoint_url = endpoint_url
        self.api_token = api_token
        self.dry_run = dry_run
        logger.debug(
            "Инициализирован StorageClient (endpoint=%s, dry_run=%s, token=Bearer %s)",
            self.endpoint_url,
            self.dry_run,
            self.api_token,
        )

    def push_track_record(self, track: SyncedTrack) -> dict[str, Any]:
        """Сохраняет запись о треке в базу данных."""
        payload = json.dumps(asdict(track), ensure_ascii=False).encode("utf-8")
        logger.debug(
            "Подготовлен JSON-пакет для трека media_id=%s (%d байт)",
            track.media_id,
            len(payload),
        )

        if self.dry_run:
            logger.info(
                "Режим dry-run: запись трека '%s - %s' (id=%s) подтверждена локально",
                track.artist,
                track.title,
                track.media_id,
            )
            return {"status": "ok", "id": track.media_id, "bytes": len(payload)}

        request = Request(
            url=f"{self.endpoint_url.rstrip('/')}/rest/v1/songs",
            data=payload,
            headers={
                "apikey": self.api_token,
                "Authorization": f"Bearer {self.api_token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urlopen(request, timeout=10) as response:
            logger.info(
                "Запись трека id=%s сохранена в Supabase (HTTP %s)",
                track.media_id,
                response.status,
            )
            return {"status": response.status, "id": track.media_id}


class TrackSyncService:
    """Пайплайн валидации, подготовки файлов и синхронизации треков."""

    def __init__(self, work_dir: Path, storage: StorageClient) -> None:
        self.work_dir = work_dir
        self.storage = storage
        self.work_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Рабочая директория сервиса готова: %s", self.work_dir.resolve())

    def parse_request(self, task: TrackTask) -> tuple[str, str, str, str]:
        """Разбирает сообщение пользователя и заголовок трека."""
        parts = task.raw_message.strip().split(maxsplit=1)
        if not parts:
            raise ValueError("Пустое сообщение от пользователя")

        url = parts[0]
        album = parts[1].strip() if len(parts) > 1 else "Без альбома"

        url_match = URL_PATTERN.match(url)
        if not url_match:
            raise ValueError(f"Неподдерживаемый формат ссылки: {url}")

        media_id = url_match.group("media_id").replace("/", "_")
        title_match = TITLE_PATTERN.match(task.raw_title)
        if title_match:
            artist = title_match.group("artist").strip()
            title = title_match.group("title").strip()
        else:
            logger.warning(
                "Не удалось выделить исполнителя из заголовка '%s', применён fallback",
                task.raw_title,
            )
            artist = "Неизвестный артист"
            title = task.raw_title.strip()

        logger.debug(
            "Метаданные распознаны: media_id=%s, artist='%s', title='%s', album='%s'",
            media_id,
            artist,
            title,
            album,
        )
        return media_id, artist, title, album

    def prepare_audio_bundle(self, media_id: str, cover_url: str | None) -> Path:
        """Создаёт локальный аудиофайл и проверяет протокол обложки."""
        audio_file = self.work_dir / f"{media_id}.mp3"
        audio_file.write_bytes(b"ID3-MOCK-AUDIO-STREAM")
        logger.debug("Сформирован временный аудиофайл: %s", audio_file)

        if cover_url and not cover_url.startswith("https://"):
            logger.warning(
                "Обложка для media_id=%s использует незащищённый протокол: %s",
                media_id,
                cover_url,
            )

        return audio_file

    def process_task(self, task: TrackTask) -> SyncedTrack | None:
        """Выполняет полный цикл обработки одного трека."""
        logger.info(
            "Начало обработки заявки от user_id=%s (сообщение='%s')",
            task.user_id,
            task.raw_message,
        )
        audio_file: Path | None = None
        try:
            media_id, artist, title, album = self.parse_request(task)
            audio_file = self.prepare_audio_bundle(media_id, task.cover_url)

            synced = SyncedTrack(
                media_id=media_id,
                artist=artist,
                title=title,
                album=album,
                audio_path=str(audio_file),
                synced_at=int(time.time()),
            )
            self.storage.push_track_record(synced)
            logger.info(
                "Заявка user_id=%s успешно завершена: '%s - %s'",
                task.user_id,
                synced.artist,
                synced.title,
            )
            return synced
        except ValueError as exc:
            logger.error(
                "Ошибка валидации заявки от user_id=%s: %s",
                task.user_id,
                exc,
            )
            return None
        except (URLError, OSError):
            logger.exception(
                "Сетевой или файловый сбой при обработке заявки user_id=%s",
                task.user_id,
            )
            return None
        finally:
            if audio_file and audio_file.exists():
                audio_file.unlink()
                logger.debug("Временный файл удалён: %s", audio_file)


def main() -> None:
    """Запуск демонстрационной очереди задач."""
    log_path = Path(__file__).parent / "songxter_sync.log"
    setup_logging(log_file=log_path)

    storage = StorageClient(
        endpoint_url=os.environ.get("SUPABASE_URL", "https://example.supabase.co"),
        api_token=os.environ.get("SUPABASE_KEY", "secret-demo-token-12345"),
        dry_run=True,
    )
    work_dir = Path(__file__).parent / "tmp_audio"
    service = TrackSyncService(work_dir=work_dir, storage=storage)

    tasks = [
        TrackTask(
            101,
            "https://youtu.be/dQw4w9WgXcQ FREERIO 2",
            "OG Buda - Дофамин",
            "https://img.example.com/1.jpg",
        ),
        TrackTask(102, "invalid-link", "Некорректная ссылка"),
        TrackTask(
            103,
            "https://soundcloud.com/saluki/ognej",
            "SALUKI - ОГНЕЙ",
            "http://insecure.example.com/2.jpg",
        ),
    ]
    for task in tasks:
        service.process_task(task)

    if work_dir.exists() and not any(work_dir.iterdir()):
        work_dir.rmdir()


if __name__ == "__main__":
    main()

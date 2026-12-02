import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DURATION_RE = re.compile(
    r"^(?:(?P<hours>\d+):)?(?P<minutes>\d{1,2}):(?P<seconds>\d{2})$"
)
FEAT_RE = re.compile(r"\s*[\(\[](?:feat\.?|ft\.?)\s+[^\)\]]+[\)\]]", re.IGNORECASE)


def parse_duration(raw: str | int) -> int:
    if isinstance(raw, int):
        if raw < 0:
            raise ValueError("Длительность не может быть отрицательной")
        return raw

    match = DURATION_RE.match(raw.strip())
    if not match:
        raise ValueError(f"Некорректный формат длительности: {raw}")

    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes"))
    seconds = int(match.group("seconds"))
    if minutes >= 60 or seconds >= 60:
        raise ValueError(f"Значения минут/секунд вне диапазона: {raw}")

    return hours * 3600 + minutes * 60 + seconds


def format_duration(total_seconds: int) -> str:
    if total_seconds < 0:
        raise ValueError("Длительность не может быть отрицательной")
    hours, rem = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


@dataclass(frozen=True)
class Track:
    track_id: str
    title: str
    artist: str
    duration_sec: int
    album: str = "Без альбома"
    plays: int = 0

    @property
    def clean_title(self) -> str:
        return FEAT_RE.sub("", self.title).strip()

    @property
    def formatted_duration(self) -> str:
        return format_duration(self.duration_sec)

    def matches(self, query: str) -> bool:
        q = query.strip().lower()
        if not q:
            return True
        return (
            q in self.title.lower()
            or q in self.artist.lower()
            or q in self.album.lower()
        )


class Playlist:
    def __init__(self, name: str, tracks: list[Track] | None = None) -> None:
        cleaned_name = name.strip()
        if not cleaned_name:
            raise ValueError("Название плейлиста не может быть пустым")
        self.name = cleaned_name
        self._tracks: list[Track] = []
        if tracks:
            for track in tracks:
                self.add_track(track)

    @property
    def tracks(self) -> list[Track]:
        return list(self._tracks)

    @property
    def total_duration(self) -> int:
        return sum(track.duration_sec for track in self._tracks)

    def add_track(self, track: Track) -> bool:
        if any(existing.track_id == track.track_id for existing in self._tracks):
            return False
        self._tracks.append(track)
        return True

    def remove_track(self, track_id: str) -> bool:
        for idx, track in enumerate(self._tracks):
            if track.track_id == track_id:
                del self._tracks[idx]
                return True
        return False

    def search(self, query: str) -> list[Track]:
        return [track for track in self._tracks if track.matches(query)]

    def top_tracks(self, limit: int = 3) -> list[Track]:
        if limit <= 0:
            raise ValueError("Лимит должен быть положительным числом")
        return sorted(self._tracks, key=lambda t: (-t.plays, t.title))[:limit]

    def save_json(self, file_path: Path) -> None:
        payload = {
            "name": self.name,
            "tracks": [asdict(track) for track in self._tracks],
        }
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load_json(cls, file_path: Path) -> "Playlist":
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        tracks = [Track(**item) for item in raw.get("tracks", [])]
        return cls(name=raw["name"], tracks=tracks)


class RemoteSyncClient:
    def __init__(self, base_url: str, token: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token

    def sync_playlist(self, playlist: Playlist) -> dict[str, Any]:
        if not playlist.tracks:
            return {"synced": 0, "status": "empty"}

        body = json.dumps(
            {
                "playlist": playlist.name,
                "tracks": [asdict(track) for track in playlist.tracks],
            },
            ensure_ascii=False,
        ).encode("utf-8")

        request = Request(
            url=f"{self.base_url}/api/v1/playlists/sync",
            data=body,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=10) as response:
                data = json.loads(response.read().decode("utf-8"))
                return {
                    "synced": data.get("synced", len(playlist.tracks)),
                    "status": "ok",
                }
        except HTTPError as exc:
            raise RuntimeError(
                f"Ошибка API при синхронизации: HTTP {exc.code}"
            ) from exc
        except URLError as exc:
            raise ConnectionError(
                f"Сервер синхронизации недоступен: {exc.reason}"
            ) from exc

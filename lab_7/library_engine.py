import re
from collections import defaultdict
from itertools import combinations

FEAT_RE = re.compile(r"\s*[\(\[](?:feat\.?|ft\.?)\s+[^\)\]]+[\)\]]", re.IGNORECASE)
NON_ALNUM_RE = re.compile(r"[^a-zA-Zа-яА-Я0-9\s]")
MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_text(raw: str) -> str:
    cleaned = FEAT_RE.sub("", raw)
    cleaned = NON_ALNUM_RE.sub(" ", cleaned)
    return MULTI_SPACE_RE.sub(" ", cleaned).strip().lower()


class TrackRecord:
    __slots__ = (
        "_norm_artist",
        "_norm_title",
        "_search_blob",
        "_tags_lower",
        "album",
        "artist",
        "duration_sec",
        "tags",
        "title",
        "track_id",
    )

    def __init__(
        self,
        track_id: int,
        title: str,
        artist: str,
        album: str,
        duration_sec: int,
        tags: list[str],
    ) -> None:
        self.track_id = track_id
        self.title = title
        self.artist = artist
        self.album = album
        self.duration_sec = duration_sec
        self.tags = tuple(tags)
        self._norm_title = normalize_text(title)
        self._norm_artist = artist.lower().strip()
        self._search_blob = f"{self._norm_title}\n{artist.lower()}\n{album.lower()}"
        self._tags_lower = frozenset(tag.lower() for tag in self.tags)

    def normalized_title(self) -> str:
        return self._norm_title


class MediaLibraryEngine:
    def __init__(self, tracks: list[TrackRecord]) -> None:
        self.tracks = tracks

    def find_duplicates(self) -> list[tuple[int, int]]:
        groups: dict[tuple[str, str], list[int]] = defaultdict(list)
        for track in self.tracks:
            groups[(track._norm_title, track._norm_artist)].append(track.track_id)

        duplicates: list[tuple[int, int]] = []
        for ids in groups.values():
            if len(ids) > 1:
                duplicates.extend(combinations(ids, 2))
        return duplicates

    def search_many(self, queries: list[str]) -> dict[str, list[int]]:
        results: dict[str, list[int]] = {}
        cache: dict[str, list[int]] = {}
        for query in queries:
            q = query.strip().lower()
            matched = cache.get(q)
            if matched is None:
                matched = [
                    track.track_id
                    for track in self.tracks
                    if q in track._search_blob or q in track._tags_lower
                ]
                cache[q] = matched
            results[query] = matched
        return results

    def build_artist_stats(self) -> dict[str, int]:
        stats: dict[str, int] = defaultdict(int)
        for track in self.tracks:
            stats[track.artist] += track.duration_sec
        return dict(stats)

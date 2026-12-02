import re


class TrackRecord:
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
        self.tags = list(tags)
        self.extra_meta = {
            "normalized": False,
            "source": "songxter",
            "version": 1,
        }

    def normalized_title(self) -> str:
        cleaned = re.sub(
            r"\s*[\(\[](?:feat\.?|ft\.?)\s+[^\)\]]+[\)\]]",
            "",
            self.title,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"[^a-zA-Zа-яА-Я0-9\s]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
        return cleaned


class MediaLibraryEngine:
    def __init__(self, tracks: list[TrackRecord]) -> None:
        self.tracks = tracks

    def find_duplicates(self) -> list[tuple[int, int]]:
        duplicates: list[tuple[int, int]] = []
        n = len(self.tracks)
        for i in range(n):
            for j in range(i + 1, n):
                if (
                    self.tracks[i].normalized_title()
                    == self.tracks[j].normalized_title()
                    and self.tracks[i].artist.lower().strip()
                    == self.tracks[j].artist.lower().strip()
                ):
                    duplicates.append(
                        (self.tracks[i].track_id, self.tracks[j].track_id)
                    )
        return duplicates

    def search_many(self, queries: list[str]) -> dict[str, list[int]]:
        results: dict[str, list[int]] = {}
        for query in queries:
            q = query.strip().lower()
            matched: list[int] = []
            for track in self.tracks:
                if (
                    q in track.normalized_title()
                    or q in track.artist.lower()
                    or q in track.album.lower()
                    or any(q == tag.lower() for tag in track.tags)
                ):
                    matched.append(track.track_id)
            results[query] = matched
        return results

    def build_artist_stats(self) -> dict[str, int]:
        stats: dict[str, int] = {}
        artists = [t.artist for t in self.tracks]
        for artist in artists:
            total = 0
            for t in self.tracks:
                if t.artist == artist:
                    total += t.duration_sec
            stats[artist] = total
        return stats

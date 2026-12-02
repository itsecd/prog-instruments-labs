import cProfile
import io
import pstats
import time
import tracemalloc
from pathlib import Path

from library_engine import MediaLibraryEngine, TrackRecord


def generate_dataset(count: int = 1500) -> list[TrackRecord]:
    artists = [
        "OG Buda",
        "SALUKI",
        "163ONMYNECK",
        "MAYOT",
        "FEDUK",
        "Boulevard Depo",
        "PHARAOH",
        "Lizer",
        "Платина",
        "SODA LUV",
    ]
    albums = ["FREERIO 2", "WILD EA$T", "NO OFFENCE", "GHETTO GARDEN", "Моряк"]
    tracks: list[TrackRecord] = []
    for i in range(count):
        artist = artists[i % len(artists)]
        base_idx = i % 500
        feat = f" (feat. {artists[(i + 3) % len(artists)]})" if i % 3 == 0 else ""
        title = f"Трек номер {base_idx}{feat}"
        album = albums[i % len(albums)]
        tags = ["hip-hop", "russian", f"year_{2020 + (i % 7)}", artist.lower()]
        tracks.append(TrackRecord(i, title, artist, album, 150 + (i % 90), tags))
    return tracks


def run_workload(count: int = 1500) -> tuple[int, int, int]:
    tracks = generate_dataset(count)
    engine = MediaLibraryEngine(tracks)
    duplicates = engine.find_duplicates()
    queries = [
        "трек номер 42",
        "saluki",
        "freerio",
        "hip-hop",
        "buda",
        "номер 199",
        "year_2025",
        "wild",
    ] * 40
    search_res = engine.search_many(queries)
    stats = engine.build_artist_stats()
    return len(duplicates), sum(len(v) for v in search_res.values()), len(stats)


def profile_run(output_path: Path) -> None:
    tracemalloc.start()
    profiler = cProfile.Profile()
    t0 = time.perf_counter()

    profiler.enable()
    dup_count, hit_count, artist_count = run_workload(1500)
    profiler.disable()

    elapsed = time.perf_counter() - t0
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream).sort_stats("tottime")
    stats.print_stats(12)

    report = (
        f"Elapsed time: {elapsed:.4f} s\n"
        f"Peak RAM (tracemalloc): {peak_mem / 1024:.2f} KB (current: {current_mem / 1024:.2f} KB)\n"
        f"Workload summary: duplicates={dup_count}, search_hits={hit_count}, artists={artist_count}\n\n"
        f"{stream.getvalue()}"
    )
    output_path.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    profile_run(Path(__file__).parent / "profile_before.txt")

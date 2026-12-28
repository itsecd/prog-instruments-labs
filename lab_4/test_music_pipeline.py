from pathlib import Path

from music_pipeline import (
    AnnotationStore,
    PageCollector,
    TrackAnnotation,
    make_annotations,
)


def test_safe_filename_uses_url_basename() -> None:
    track = next(
        make_annotations("lo-fi / chill", ["https://assets.mixkit.co/a/01-sec.mp3"])
    )
    assert track.filename == "lo-fi_chill_001_01-sec.mp3"


def test_collector_deduplicates_links_in_first_seen_order() -> None:
    pages = {
        "https://mixkit.co/page/1": '<audio src="https://assets.mixkit.co/a.mp3">',
        "https://mixkit.co/page/2": '<a href="https://assets.mixkit.co/a.mp3">a</a>'
        '<a href="https://assets.mixkit.co/b.mp3">b</a>',
    }
    collector = PageCollector(pages.__getitem__)

    assert collector.collect(pages) == [
        "https://assets.mixkit.co/a.mp3",
        "https://assets.mixkit.co/b.mp3",
    ]


def test_store_appends_and_keeps_one_header(tmp_path: Path) -> None:
    store = AnnotationStore(tmp_path / "nested" / "tracks.csv")
    track = TrackAnnotation(
        "ambient", "https://assets.mixkit.co/a.mp3", "a.mp3", "0:12"
    )

    assert store.append([track]) == 1
    assert store.append([track]) == 1
    lines = store.path.read_text(encoding="utf-8").splitlines()
    assert lines.count("genre,url,filename,duration") == 1
    assert len(lines) == 3

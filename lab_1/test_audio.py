from pathlib import Path

from downloader import create_csv
from iterator_module import AudioIterator
from parser_module import parse_duration


def test_csv_roundtrip(tmp_path: Path) -> None:
    audio = tmp_path / "voice,01.mp3"
    audio.touch()
    annotation = str(tmp_path / "index.csv")
    create_csv(list(AudioIterator(str(tmp_path))), annotation)
    assert list(AudioIterator(annotation)) == [str(audio)]


def test_duration() -> None:
    assert parse_duration(" 01:09 ") == 69
    assert parse_duration("broken") == 0

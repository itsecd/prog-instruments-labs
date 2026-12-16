import os
import csv
import pytest
from due import AudioIterator


def _write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_directory_loads_only_mp3(tmp_path):
    (tmp_path / "a.mp3").write_bytes(b"x")
    (tmp_path / "b.wav").write_bytes(b"x")
    (tmp_path / "c.txt").write_text("no")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "d.mp3").write_bytes(b"x")
    it = AudioIterator(str(tmp_path))
    assert len(it) == 2
    names = {os.path.basename(p) for p in it._paths}
    assert names == {"a.mp3", "d.mp3"}


def test_directory_includes_uppercase_extension(tmp_path):
    (tmp_path / "A.MP3").write_bytes(b"x")
    it = AudioIterator(str(tmp_path))
    assert len(it) == 1


def test_iteration_resets_and_stops(tmp_path):
    for n in ["a.mp3", "b.mp3", "c.mp3"]:
        (tmp_path / n).write_bytes(b"x")
    it = AudioIterator(str(tmp_path))
    first = list(it)
    assert len(first) == 3
    assert set(list(it)) == set(first)
    with pytest.raises(StopIteration):
        next(it)


def test_csv_keeps_only_existing_paths(tmp_path):
    f1 = tmp_path / "a.mp3"
    f1.write_bytes(b"x")
    csvp = tmp_path / "ann.csv"
    _write_csv(
        csvp,
        [{"absolute_path": str(f1)}, {"absolute_path": str(tmp_path / "missing.mp3")}],
        ["absolute_path"],
    )
    it = AudioIterator(str(csvp))
    assert len(it) == 1
    assert it._paths[0] == str(f1)


def test_csv_missing_column_raises(tmp_path):
    csvp = tmp_path / "ann.csv"
    _write_csv(csvp, [{"wrong": "x"}], ["wrong"])
    with pytest.raises(Exception):
        AudioIterator(str(csvp))


def test_invalid_source_raises_valueerror(tmp_path):
    with pytest.raises(ValueError):
        AudioIterator(str(tmp_path / "nope.xyz"))


def test_get_file_info_existing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "a.mp3"
    f.write_bytes(b"abcd")
    it = AudioIterator(str(tmp_path))
    info = it.get_file_info(str(f))
    assert info["filename"] == "a.mp3"
    assert info["file_size"] == 4
    assert os.path.isabs(info["absolute_path"])


def test_get_file_info_missing_size_zero(tmp_path):
    it = AudioIterator(str(tmp_path))
    info = it.get_file_info(str(tmp_path / "missing.mp3"))
    assert info["file_size"] == 0


def test_load_from_directory_missing_raises(tmp_path):
    it = AudioIterator(str(tmp_path))
    it.source = str(tmp_path / "nope")
    with pytest.raises(FileNotFoundError):
        it._load_paths_from_directory()


def test_load_from_csv_missing_raises(tmp_path):
    it = AudioIterator(str(tmp_path))
    it.source = str(tmp_path / "missing.csv")
    with pytest.raises(FileNotFoundError):
        it._load_paths_from_csv()
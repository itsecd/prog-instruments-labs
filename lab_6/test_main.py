import csv
import os
from pathlib import Path

import pytest

import main


# ------------------------------------------------------------
# 1. Параметризованный тест _is_image_file
# ------------------------------------------------------------

@pytest.mark.parametrize(
    "filename, expected",
    [
        ("photo.jpg", True),
        ("image.JPEG", True),
        ("pic.png", True),
        ("anim.gif", True),
        ("scan.BMP", True),
        ("vector.webp", True),
        ("doc.txt", False),
        ("archive.zip", False),
        ("noextension", False),
        ("image.tiff", True),  # в _is_image_file tiff есть
    ],
)
def test_is_image_file_parametrized(filename, expected):
    iterator = main.ImagePathIterator.__new__(main.ImagePathIterator)
    assert iterator._is_image_file(filename) is expected


# ------------------------------------------------------------
# 2. Тесты parse_arguments (monkeypatch sys.argv)
# ------------------------------------------------------------

def test_parse_arguments_valid(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--keywords", "cats,dogs",
            "--count", "100",
            "--output_dir", "out",
            "--annotation_file", "ann.csv",
            "--timeout", "20",
        ],
    )
    args = main.parse_arguments()
    assert args.keywords == "cats,dogs"
    assert args.count == 100
    assert args.output_dir == "out"
    assert args.annotation_file == "ann.csv"
    assert args.timeout == 20


def test_parse_arguments_default_timeout(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--keywords", "cats",
            "--count", "50",
            "--output_dir", "out",
            "--annotation_file", "ann.csv",
        ],
    )
    args = main.parse_arguments()
    assert args.timeout == 15


@pytest.mark.parametrize("count", ["49", "1001"])
def test_parse_arguments_count_out_of_range(monkeypatch, count):
    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--keywords", "cats",
            "--count", count,
            "--output_dir", "out",
            "--annotation_file", "ann.csv",
        ],
    )
    with pytest.raises(SystemExit):
        main.parse_arguments()


def test_parse_arguments_missing_required(monkeypatch):
    monkeypatch.setattr("sys.argv", ["main.py"])
    with pytest.raises(SystemExit):
        main.parse_arguments()


# ------------------------------------------------------------
# 3. Тесты create_annotation (tmp_path)
# ------------------------------------------------------------

def test_create_annotation(tmp_path):
    output_dir = tmp_path / "out"
    keyword_dir = output_dir / "cats"
    keyword_dir.mkdir(parents=True)
    file1 = keyword_dir / "1.jpg"
    file1.write_bytes(b"\xff\xd8\xff")

    annotation_file = tmp_path / "ann.csv"

    main.create_annotation([str(file1)], str(output_dir), str(annotation_file))

    assert annotation_file.exists()
    with open(annotation_file, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["absolute_path"] == os.path.abspath(str(file1))
    assert rows[0]["relative_path"] == os.path.relpath(str(file1), str(output_dir))
    assert rows[0]["keyword"] == "cats"


# ------------------------------------------------------------
# 4. Тесты ImagePathIterator
# ------------------------------------------------------------

def test_iterator_from_directory(tmp_path):
    img1 = tmp_path / "cats" / "1.jpg"
    img2 = tmp_path / "cats" / "2.PNG"
    txt = tmp_path / "cats" / "note.txt"
    for p in (img1, img2, txt):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"data")

    it = main.ImagePathIterator(str(tmp_path))
    assert len(it) == 2
    paths = list(it)
    assert set(paths) == {str(img1), str(img2)}
    stats = it.get_keyword_stats()
    assert stats.get("cats") == 2


def test_iterator_from_csv_filters_missing(tmp_path):
    img = tmp_path / "cats" / "1.jpg"
    img.parent.mkdir(parents=True)
    img.write_bytes(b"data")

    missing = tmp_path / "missing.jpg"
    annotation = tmp_path / "ann.csv"
    with open(annotation, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["absolute_path", "relative_path", "keyword"])
        writer.writerow([str(img), "cats/1.jpg", "cats"])
        writer.writerow([str(missing), "missing.jpg", "cats"])

    it = main.ImagePathIterator(str(annotation))
    assert len(it) == 1
    assert list(it) == [str(img)]


def test_iterator_invalid_source(tmp_path):
    bad = tmp_path / "not_a_csv.txt"
    bad.write_text("hello")
    with pytest.raises(ValueError):
        main.ImagePathIterator(str(bad))


# ------------------------------------------------------------
# 5. Тесты download_images (мок download_images_for_keyword)
# ------------------------------------------------------------

def test_download_images_splits_and_truncates(monkeypatch, tmp_path):
    calls = []

    def fake_download(keyword, count, output_dir, timeout=15):
        calls.append((keyword, count))
        return [f"{output_dir}/{keyword}/{i}.jpg" for i in range(count)]

    monkeypatch.setattr(main, "download_images_for_keyword", fake_download)

    result = main.download_images(
        ["cats", "dogs"], total_count=5, output_dir=str(tmp_path)
    )
    assert calls == [("cats", 2), ("dogs", 2)]
    assert len(result) == 4


def test_download_images_handles_exception(monkeypatch, tmp_path):
    def fake_download(keyword, count, output_dir, timeout=15):
        if keyword == "cats":
            raise RuntimeError("boom")
        return [f"{output_dir}/{keyword}/1.jpg"]

    monkeypatch.setattr(main, "download_images_for_keyword", fake_download)

    result = main.download_images(
        ["cats", "dogs"], total_count=2, output_dir=str(tmp_path)
    )
    assert result == [f"{tmp_path}/dogs/1.jpg"]


# ------------------------------------------------------------
# 6. Тест download_images_for_keyword с моком BingImageCrawler
# ------------------------------------------------------------

def test_download_images_for_keyword_with_mock(monkeypatch, tmp_path):
    created = {}

    class FakeCrawler:
        def __init__(self, storage=None, **kwargs):
            created["root_dir"] = storage["root_dir"]
            self.downloader = type("D", (), {"timeout": 15})()

        def crawl(self, keyword=None, max_num=None, file_idx_offset=None):
            root = Path(created["root_dir"])
            root.mkdir(parents=True, exist_ok=True)
            (root / "1.jpg").write_bytes(b"\xff\xd8\xff")
            (root / "2.png").write_bytes(b"\x89PNG")
            (root / "empty.jpg").write_bytes(b"")
            (root / "note.txt").write_text("x")

    monkeypatch.setattr(main, "BingImageCrawler", FakeCrawler)

    files = main.download_images_for_keyword(
        "cats dogs", count=2, output_dir=str(tmp_path)
    )
    assert created["root_dir"] == str(tmp_path / "cats_dogs")
    names = sorted(Path(f).name for f in files)
    assert names == ["1.jpg", "2.png"]

    # ------------------------------------------------------------
# 7. Тесты для повышения покрытия (main и ошибки CSV)
# ------------------------------------------------------------

def test_load_from_annotation_handles_exception(tmp_path, capsys):
    # Файл существует, но чтение падает (например, не CSV или нет колонки)
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("not,a,valid\nannotation", encoding="utf-8")

    it = main.ImagePathIterator(str(bad_csv))
    assert len(it) == 0
    captured = capsys.readouterr()
    assert "Ошибка при чтении аннотации" in captured.out


def test_main_success(monkeypatch, tmp_path):
    # Создаём реальный файл, чтобы os.path.getsize не падал
    out_dir = tmp_path / "out"
    cats_dir = out_dir / "cats"
    cats_dir.mkdir(parents=True)
    real_file = cats_dir / "1.jpg"
    real_file.write_bytes(b"\xff\xd8\xff")

    monkeypatch.setattr(
        main,
        "parse_arguments",
        lambda: type(
            "Args",
            (),
            {
                "keywords": "cats",
                "count": 50,
                "output_dir": str(out_dir),
                "annotation_file": str(tmp_path / "ann.csv"),
                "timeout": 15,
            },
        )(),
    )

    fake_files = [str(real_file)]
    monkeypatch.setattr(main, "download_images", lambda *a, **k: fake_files)

    created = {}

    def fake_create_annotation(files, output_dir, annotation_file):
        created["files"] = files
        created["annotation_file"] = annotation_file
        Path(annotation_file).write_text("absolute_path\n" + files[0], encoding="utf-8")

    monkeypatch.setattr(main, "create_annotation", fake_create_annotation)

    class FakeIterator:
        def __init__(self, source):
            self.source = source

        def __len__(self):
            return len(fake_files)

        def __iter__(self):
            return iter(fake_files)

        def get_keyword_stats(self):
            return {"cats": 1}

    monkeypatch.setattr(main, "ImagePathIterator", FakeIterator)

    main.main()
    assert created["files"] == fake_files
    assert created["annotation_file"] == str(tmp_path / "ann.csv")


def test_main_no_files(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(
        main,
        "parse_arguments",
        lambda: type(
            "Args",
            (),
            {
                "keywords": "cats",
                "count": 50,
                "output_dir": str(tmp_path / "out"),
                "annotation_file": str(tmp_path / "ann.csv"),
                "timeout": 15,
            },
        )(),
    )
    monkeypatch.setattr(main, "download_images", lambda *a, **k: [])

    main.main()
    captured = capsys.readouterr()
    assert "Не удалось скачать ни одного изображения" in captured.out


def test_main_handles_exception(monkeypatch, capsys):
    def boom():
        raise RuntimeError("fail")

    monkeypatch.setattr(main, "parse_arguments", boom)

    with pytest.raises(SystemExit) as exc:
        main.main()
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "Ошибка выполнения программы" in captured.out
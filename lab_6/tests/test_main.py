import sys
import pytest
import main


def test_main_success_and_output_truncation(tmp_path, monkeypatch, capsys):
    dataset_dir = tmp_path / "music"
    annotation_file = tmp_path / "ann.csv"
    fake_files = [
        (f"/abs/track_{i}.mp3", f"music/track_{i}.mp3") for i in range(1, 5)
    ]

    recorded_args = {}

    def fake_scrape(limit, save_dir):
        recorded_args["limit"] = limit
        recorded_args["save_dir"] = save_dir
        return fake_files

    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "-l", "4", "-d", str(dataset_dir), "-a", str(annotation_file)],
    )
    monkeypatch.setattr(main, "scrape_mixkit_audio", fake_scrape)

    main.main()

    out = capsys.readouterr().out
    assert recorded_args == {"limit": 4, "save_dir": str(dataset_dir)}
    assert annotation_file.is_file()
    assert "Файл 1: /abs/track_1.mp3" in out
    assert "Файл 3: /abs/track_3.mp3" in out
    assert "(остальные файлы скрыты)" in out
    assert "Файл 4:" not in out


def test_main_exits_when_no_files_downloaded(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["main.py", "-l", "3"])
    monkeypatch.setattr(main, "scrape_mixkit_audio", lambda limit, save_dir: [])

    with pytest.raises(SystemExit) as exc_info:
        main.main()

    assert exc_info.value.code == 1
    assert "Файлы не были скачаны" in capsys.readouterr().out


def test_main_handles_iterator_exception(tmp_path, monkeypatch, capsys):
    annotation_file = tmp_path / "ann.csv"
    monkeypatch.setattr(sys, "argv", ["main.py", "-a", str(annotation_file)])
    monkeypatch.setattr(
        main,
        "scrape_mixkit_audio",
        lambda limit, save_dir: [("/abs/track_1.mp3", "dataset/track_1.mp3")],
    )
    monkeypatch.setattr(main, "save_annotation", lambda data, filepath: None)

    def broken_iterator(_):
        raise RuntimeError("Iterator init failed")

    monkeypatch.setattr(main, "FilePathIterator", broken_iterator)

    main.main()
    assert "Ошибка при работе с итератором" in capsys.readouterr().out
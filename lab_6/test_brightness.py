import csv
import math
import sys

import pytest
from PIL import Image

from lab_6 import brightness


@pytest.mark.parametrize(("color", "mean"), [(0, 0), (127, 127), (255, 255)])
def test_solid_image(tmp_path, color, mean):
    path = tmp_path / "image.png"
    Image.new("L", (4, 3), color).save(path)
    assert brightness.compute_brightness(path) == mean


@pytest.mark.parametrize(("step", "starts"), [(15, 17), (16, 16), (256, 1)])
def test_bins_cover_full_range(step, starts):
    bins = brightness.histogram_bins(step)
    assert bins[0] == 0 and bins[-1] == 255
    assert bins == sorted(set(bins))
    assert len(bins) == starts + 1


def test_measure_images_sorts_and_reports_missing(tmp_path, capsys):
    source = tmp_path / "input.csv"
    source.write_text(
        "absolute_path\nlight.png\nmissing.png\ndark.png\n", encoding="utf-8"
    )
    Image.new("L", (1, 1), 200).save(tmp_path / "light.png")
    Image.new("L", (1, 1), 20).save(tmp_path / "dark.png")
    columns, rows = brightness.measure_images(source)
    assert columns == ["absolute_path", "brightness"]
    assert [row["absolute_path"] for row in rows] == [
        "dark.png",
        "light.png",
        "missing.png",
    ]
    assert rows[0]["brightness"] == 20
    assert math.isnan(rows[-1]["brightness"])
    assert "missing.png" in capsys.readouterr().err


@pytest.mark.parametrize("data", ["path\na.png\n", "absolute_path,name\na.png\n"])
def test_malformed_csv(tmp_path, data):
    path = tmp_path / "input.csv"
    path.write_text(data, encoding="utf-8")
    with pytest.raises(ValueError):
        brightness.measure_images(path)


def test_write_results_leaves_missing_brightness_blank(tmp_path):
    path = tmp_path / "output.csv"
    brightness.write_results(
        path,
        ["absolute_path", "brightness"],
        [
            {"absolute_path": "broken.png", "brightness": math.nan},
        ],
    )
    with path.open(newline="", encoding="utf-8") as file:
        assert list(csv.DictReader(file)) == [
            {"absolute_path": "broken.png", "brightness": ""},
        ]


def test_main_writes_both_outputs(tmp_path, monkeypatch):
    source = tmp_path / "input.csv"
    source.write_text("absolute_path\nimage.png\n", encoding="utf-8")
    Image.new("L", (3, 3), 50).save(tmp_path / "image.png")
    result, chart = tmp_path / "output.csv", tmp_path / "chart.png"
    monkeypatch.setattr(
        sys,
        "argv",
        ["brightness", str(source), "--csv", str(result), "--histogram", str(chart)],
    )
    brightness.main()
    assert "image.png,50.0" in result.read_text(encoding="utf-8")
    assert chart.read_bytes().startswith(b"\x89PNG")


def test_invalid_step_falls_back(capsys):
    assert brightness.parse_step("7") == 16
    assert "8–256" in capsys.readouterr().err


def test_main_exits_when_csv_is_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["brightness", str(tmp_path / "missing.csv")])
    with pytest.raises(SystemExit) as error:
        brightness.main()
    assert error.value.code == 1
    assert "missing.csv" in capsys.readouterr().err

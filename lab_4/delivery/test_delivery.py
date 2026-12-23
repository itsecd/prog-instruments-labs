import pytest
from delivery import analyze, describe, render, save_report


@pytest.mark.parametrize(
    "zone,grams,express,total",
    [("city", 1000, 0, 130), ("region", 1001, 1, 520), ("city", 1, 1, 280)],
)
def test_tariff(zone, grams, express, total):
    assert (
        analyze([{"zone": zone, "grams": grams, "express": express}])[0]["rubles"]
        == total
    )


def test_describe_counts_missing_and_normalizes_values():
    rows = [{"b": None, "a": " 0 "}, {"a": 0}, {"a": " "}, {"a": "city"}]
    assert describe(rows) == [
        {"column": "a", "filled": 3, "missing": 1, "distinct": 2, "max_length": 4},
        {"column": "b", "filled": 0, "missing": 4, "distinct": 0, "max_length": 0},
    ]


def test_empty_report():
    assert describe([]) == []
    assert render([], "table") == "Нет результатов"
    assert render([], "json") == "[]"


def test_table_alignment_and_missing_cells():
    rows = [{"z": "дом", "a": 5}, {"z": "я", "b": 10}]
    assert render(rows, "table") == (
        "z   | a | b\n----+---+---\nдом | 5 |\nя   |   | 10"
    )


def test_csv_keeps_first_seen_column_order(tmp_path):
    path = tmp_path / "report.csv"
    save_report(path, [{"z": 2, "a": 3}, {"b": 4}])
    assert path.read_text(encoding="utf-8").splitlines() == ["z,a,b", "2,3,", ",,4"]


def test_json_preserves_unicode_and_indentation():
    assert render([{"zone": "город"}], "json") == (
        '[\n  {\n    "zone": "город"\n  }\n]'
    )

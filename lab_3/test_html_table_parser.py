"""Tests for the HTML table parser."""

from pathlib import Path

import pytest

from html_table_parser import (
    clean_cell,
    find_links,
    find_tables,
    get_caption,
    normalize_number,
    parse_page,
    save_csv,
)

SAMPLE = Path(__file__).with_name("sample_cities.html").read_text(encoding="utf-8")


def test_clean_cell_removes_tags_entities_and_footnotes() -> None:
    raw = '<a href="/x">Москва</a>[1]&nbsp;<b>City</b><sup>[a]</sup>'
    assert clean_cell(raw) == "Москва City"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("13\xa0010\xa0112", "13010112"),
        ("2 561,5", "2561.5"),
        ("-7,25", "-7.25"),
        ("Москва", "Москва"),
        ("12 abc", "12 abc"),
    ],
)
def test_normalize_number(value: str, expected: str) -> None:
    assert normalize_number(value) == expected


def test_find_links_supports_both_quote_types() -> None:
    raw = "<a href=\"/a\">A</a> <a class='x' href='/b'>B</a>"
    assert find_links(raw) == ["/a", "/b"]


def test_find_tables_ignores_comments_and_scripts() -> None:
    assert len(find_tables(SAMPLE)) == 2


def test_caption() -> None:
    assert get_caption(find_tables(SAMPLE)[0]) == "Крупнейшие города России"


def test_parse_first_table() -> None:
    header, rows = parse_page(SAMPLE)
    assert header == ["№", "Город", "Население", "Площадь, км²", "Сайт"]
    assert len(rows) == 4
    assert rows[0] == ["1", "Москва", "13010112", "2561.5", "mos.ru"]
    assert rows[2][1] == "Новосибирск"
    assert rows[2][4] == ""
    assert rows[3][1] == "Екатеринбург"


def test_parse_second_table() -> None:
    header, rows = parse_page(SAMPLE, 1)
    assert header == ["Река", "Длина, км"]
    assert rows == [["Волга", "3530"], ["Лена", "4400"]]


def test_missing_table() -> None:
    with pytest.raises(IndexError):
        parse_page(SAMPLE, 5)


def test_save_csv(tmp_path: Path) -> None:
    target = tmp_path / "out.csv"
    header, rows = parse_page(SAMPLE, 1)
    save_csv(target, header, rows)
    assert target.read_text(encoding="utf-8").splitlines() == [
        "Река,\"Длина, км\"",
        "Волга,3530",
        "Лена,4400",
    ]

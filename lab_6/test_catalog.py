import csv
import runpy
from pathlib import Path
from typing import IO

import pytest
from catalog import ROOT, CatalogParser, Mouse, export_catalog, parse_card


@pytest.fixture
def card() -> str:
    return "Mini | 5 990,50 руб. | 52,5 г | 26 000 dpi | 7 шт."


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=";"))


def test_normalizes_product(card: str) -> None:
    assert parse_card("MS-1000", card) == Mouse(
        "MS-1000", "Mini", "5990.50", "52.5", 26000, 7
    )


@pytest.mark.parametrize(
    "sku", ["", "MS1000", "ms-1000", "M-1234", "ABCDE-1234", "MS-12345"]
)
def test_rejects_invalid_sku(sku: str, card: str) -> None:
    with pytest.raises(ValueError, match="неверный артикул"):
        parse_card(sku, card)


@pytest.mark.parametrize(
    ("price", "expected"),
    [("5990 ₽", "5990.00"), ("1 руб", "1.00"), ("1 234 567.09 ₽", "1234567.09")],
)
def test_price_formats(price: str, expected: str, card: str) -> None:
    mouse = parse_card("MS-1000", card.replace("5 990,50 руб.", price))
    assert mouse.price_rub == expected


@pytest.mark.parametrize(
    ("index", "bad_value", "message"),
    [
        (0, "", "название"),
        (1, "6 99 ₽", "цена"),
        (2, "-1 г", "вес"),
        (3, "12O00 DPI", "разрешение"),
        (4, "7 шт. extra", "остаток"),
    ],
)
def test_invalid_field(index: int, bad_value: str, message: str, card: str) -> None:
    parts = card.split(" | ")
    parts[index] = bad_value
    with pytest.raises(ValueError, match=message):
        parse_card("MS-1000", " | ".join(parts))


def test_rejects_incomplete_card() -> None:
    with pytest.raises(ValueError, match="четыре характеристики"):
        parse_card("MS-1000", "Mini | 999 ₽")


def test_out_of_stock(card: str) -> None:
    assert parse_card("MS-1000", card.replace("7 шт.", "Нет в наличии")).stock == 0


def test_parser_extracts_nested_text_and_entities() -> None:
    parser = CatalogParser()
    parser.feed(
        '<h1>Каталог</h1><article data-sku="MS-1000"><b>A &amp; B</b> | 5&nbsp;900 ₽</article>'
    )
    parser.close()
    assert parser.cards == [("MS-1000", "A & B | 5 900 ₽")]


def test_empty_catalog_writes_header_only(tmp_path: Path) -> None:
    source, target = tmp_path / "empty.html", tmp_path / "out.csv"
    source.write_text("<p>Нет товаров</p>", encoding="utf-8")
    assert export_catalog(source, target) == (0, 0)
    assert target.read_text(encoding="utf-8-sig").splitlines() == [
        "sku;name;price_rub;weight_g;dpi;stock"
    ]


def test_duplicate_keeps_first_valid_card(
    tmp_path: Path, card: str, capsys: pytest.CaptureFixture[str]
) -> None:
    source, target = tmp_path / "items.html", tmp_path / "out.csv"
    source.write_text(
        "".join(
            f'<article data-sku="MS-1000">{text}</article>'
            for text in ["broken", card, card.replace("Mini", "Pro")]
        ),
        encoding="utf-8",
    )
    assert export_catalog(source, target) == (1, 2)
    assert [row["name"] for row in read_rows(target)] == ["Mini"]
    assert "повтор артикула" in capsys.readouterr().out


def test_read_failure_preserves_previous_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "out.csv"
    target.write_bytes(b"previous")

    def denied(self: Path, encoding: str) -> str:
        raise PermissionError(self.name)

    monkeypatch.setattr(Path, "read_text", denied)
    with pytest.raises(PermissionError, match="catalog.html"):
        export_catalog(ROOT / "catalog.html", target)
    assert target.read_bytes() == b"previous"


def test_export_quotes_semicolon(tmp_path: Path, card: str) -> None:
    source, target = tmp_path / "items.html", tmp_path / "out.csv"
    text = card.replace("Mini", "Mini; Pro")
    source.write_text(f'<article data-sku="MS-1000">{text}</article>', encoding="utf-8")
    assert export_catalog(source, target) == (1, 0)
    assert read_rows(target)[0]["name"] == "Mini; Pro"


def test_script_on_sample(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "mice.csv"
    original_open = Path.open

    def redirect_output(
        path: Path,
        mode: str = "r",
        *,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> IO[str]:
        if path == ROOT / "mice.csv":
            path = target
        return original_open(
            path, mode, encoding=encoding, errors=errors, newline=newline
        )

    monkeypatch.setattr(Path, "open", redirect_output)
    runpy.run_path(str(ROOT / "catalog.py"), run_name="__main__")
    assert "Записано в mice.csv: 5. Пропущено: 3." in capsys.readouterr().out
    rows = read_rows(target)
    assert len(rows) == 5
    assert len({row["sku"] for row in rows}) == 5

"""Unit tests for extraction, validation and normalization."""

import pytest

from catalog_parser.parser import (
    InvalidCard, build_row, clean_text, extract_fields, normalize_price, parse_catalog,
)
from catalog_parser.patterns import span_pattern


def test_catalog_fixture(catalog_path):
    rows, errors = parse_catalog(catalog_path.read_text(encoding="utf-8"))
    assert [row["sku"] for row in rows] == [
        "MS-1001", "KB-1002", "CB-1003", "HB-1004", "HP-1005", "ST-1006",
    ]
    assert len(errors) == 3
    assert [message.split(":")[0] for message in errors] == [
        "Карточка 7", "Карточка 8", "Карточка 9",
    ]


@pytest.mark.parametrize("value,expected", [
    ("  Кабель <b>USB</b>&nbsp;&amp;  адаптер ", "Кабель USB & адаптер"),
    ("\n A\t B \r\n", "A B"),
    ("<b></b>", ""),
])
def test_clean_text(value, expected):
    assert clean_text(value) == expected


@pytest.mark.parametrize("price,expected", [
    ("899 ₽", "899.00"), ("1&nbsp;250,50 ₽", "1250.50"),
    ("3999,00 ₽", "3999.00"), ("0 ₽", "0.00"), ("1 234 567,09 ₽", "1234567.09"),
])
def test_valid_prices(make_card, price, expected):
    rows, errors = parse_catalog(make_card(price=price))
    assert errors == []
    assert rows[0]["price_rub"] == expected


@pytest.mark.parametrize("price", ["12,5 ₽", "1 20 ₽", "-500 ₽", "500 USD", "100 ₽ extra"])
def test_invalid_prices(make_card, price):
    rows, errors = parse_catalog(make_card(price=price))
    assert rows == []
    assert len(errors) == 1 and "price" in errors[0]


@pytest.mark.parametrize("field,value", [
    ("sku", "abc123"), ("sku", "AB-12345"), ("availability", "Неизвестно"),
    ("name", ""), ("name", "a" * 121),
])
def test_invalid_fields(make_card, field, value):
    rows, errors = parse_catalog(make_card(**{field: value}))
    assert rows == []
    assert len(errors) == 1 and f"неверное поле {field}" in errors[0]


def test_missing_field(make_card):
    body = make_card().replace('<span class="availability">В наличии</span>', "")
    with pytest.raises(InvalidCard, match="availability отсутствует"):
        extract_fields(body)


def test_repeated_field(make_card):
    source = make_card().replace("</h2>", "</h2><h2>Другое название</h2>")
    assert parse_catalog(source) == ([], ["Карточка 1: поле name отсутствует или повторяется"])


def test_first_error_schema_order(make_card):
    assert parse_catalog(make_card(sku="bad", price="bad")) == (
        [], ["Карточка 1: неверное поле sku: 'bad'"],
    )


def test_duplicate_sku(make_card):
    rows, errors = parse_catalog(make_card() + make_card())
    assert len(rows) == 1
    assert errors == ["Карточка 2: повтор артикула AB-1234"]


def test_rejected_card_does_not_reserve_sku(make_card):
    rows, errors = parse_catalog(make_card(price="bad") + make_card())
    assert [row["sku"] for row in rows] == ["AB-1234"]
    assert errors == ["Карточка 1: неверное поле price: 'bad'"]


def test_no_cards():
    assert parse_catalog("<p>Пустая страница</p>") == ([], ["Карточки товаров не найдены"])


def test_build_row():
    assert build_row({"name": "Товар", "sku": "AB-1234", "price": "1 250,50 ₽",
                      "availability": "НЕТ В НАЛИЧИИ"}) == {
        "name": "Товар", "sku": "AB-1234", "price_rub": "1250.50",
        "availability": "Нет в наличии",
    }


def test_normalize_price():
    assert normalize_price("12 345,67 ₽") == "12345.67"


def test_span_pattern_escapes_class():
    pattern = span_pattern("price.extra")
    assert pattern.findall('<span class="price.extra">yes</span>') == ["yes"]
    assert pattern.findall('<span class="priceXextra">no</span>') == []


def test_warning_events(make_card, caplog, isolated_logger):
    with caplog.at_level("WARNING", logger="catalog_parser"):
        parse_catalog(make_card() + make_card())
        parse_catalog("<p>empty</p>")
    assert any("card.duplicate" in r.message for r in caplog.records)
    assert any("parse.empty" in r.message for r in caplog.records)

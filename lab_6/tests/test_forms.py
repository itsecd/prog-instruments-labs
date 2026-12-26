"""Проверка правил разбора и отбора анкет."""

import pytest

from lab_6.processing import check_form, filter_forms, parse_field, split_forms


@pytest.mark.parametrize("text", ["", " \t", "\r\n\n  "])
def test_blank_input(text):
    """Пустые файлы нельзя обрабатывать как файлы без совпадений."""
    with pytest.raises(ValueError, match="Файл пуст"):
        split_forms(text)


def test_multiple_blank_lines(anna, ivan):
    text = f"  {anna}\n \t\n\n{ivan}\n"

    assert split_forms(text) == [anna, ivan]


def test_parse_only_first_colon():
    assert parse_field(" Время : 12:45 ") == ("Время", "12:45")


def test_ignore_number_line():
    assert parse_field("19)") == ("", "")


@pytest.mark.parametrize("sex", ["Ж", "ж", "Женский", "женский"])
def test_all_accepted_sex_values(sex):
    form = f"Пол: {sex}\r\nИмя: Александра"

    assert check_form(form)


@pytest.mark.parametrize("name", ["Алёна", "Анна-Мария", "Алиса"])
def test_cyrillic_names(name):
    assert check_form(f"Имя: {name}\nПол: ж")


@pytest.mark.parametrize("name", ["Anna", "анна", "Яна", ""])
def test_reject_other_initials(name):
    assert not check_form(f"Имя: {name}\nПол: Ж")


@pytest.mark.parametrize(
    "form",
    [
        "Имя: Анна",
        "Пол: Ж",
        "Имя: Артём\nПол: М",
        "НеИмя: Анна\nПол: ж",
        "Имя: Анна\nДругойПол: Ж",
    ],
)
def test_reject_incomplete_or_wrong_fields(form):
    assert not check_form(form)


def test_fields_cannot_cross_form_boundary():
    text = "Имя: Анна\nПол: М\n\nИмя: Ольга\nПол: Ж"

    assert filter_forms(split_forms(text)) == []


def test_preserve_order_and_other_fields(anna, ivan):
    second = "3)\nИмя: Алиса\nГород: Самара\nПол: Женский"
    text = f"{anna}\n\n{ivan}\n\n{second}"

    assert filter_forms(split_forms(text)) == [anna, second]

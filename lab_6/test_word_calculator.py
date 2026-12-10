from fractions import Fraction

import pytest

from word_calculator import (
    calc_expression,
    clean_fraction_word,
    fraction_name,
    fraction_to_words,
    number_to_word,
    parse_fraction,
    parse_number,
    run_calc,
    words_to_number,
)


def test_words_to_number():
    assert words_to_number(['сто', 'двадцать', 'три']) == 123


def test_unknown_number():
    with pytest.raises(ValueError, match='Неизвестное число'):
        words_to_number(['яблоко'])


def test_clean_fraction_word():
    assert clean_fraction_word('пятых') == 'пят'
    assert clean_fraction_word('пят') == 'пят'


def test_parse_fraction():
    assert parse_fraction(['две', 'пятых']) == (2, 5)


def test_unknown_fraction():
    with pytest.raises(ValueError, match='Неизвестное дробное слово'):
        parse_fraction(['две', 'яблока'])


@pytest.mark.parametrize('text, expected', [
    ('ноль', Fraction(0)),
    ('двадцать три', Fraction(23)),
    ('две пятых', Fraction(2, 5)),
    ('три и две пятых', Fraction(17, 5)),
    ('минус две пятых', Fraction(-2, 5)),
    ('минус минус пять', Fraction(5)),
])
def test_parse_number(text, expected):
    assert parse_number(text.split()) == expected


@pytest.mark.parametrize('expression, expected', [
    ('два плюс три', Fraction(5)),
    ('два минус пять', Fraction(-3)),
    ('четыре умножить на три', Fraction(12)),
    ('минус два плюс три', Fraction(1)),
    ('две пятых плюс одна пятая', Fraction(3, 5)),
    ('пять умножить на ноль', Fraction(0)),
    ('минус минус пять', Fraction(5)),
    ('сорок два', Fraction(42)),
])
def test_calc_expression(expression, expected):
    assert calc_expression(expression.split()) == expected


def test_fraction_name():
    assert fraction_name(5) == 'пятая'
    assert fraction_name(5, remainder=True) == 'пятых'
    assert fraction_name(21) == 'двадцать первая'


def test_number_to_word():
    assert number_to_word(123) == 'сто двадцать три'
    assert number_to_word(-7) == 'минус семь'
    assert number_to_word(0) == 'ноль'


def test_fraction_to_words():
    assert fraction_to_words(Fraction(0)) == 'ноль'
    assert fraction_to_words(Fraction(2, 5)) == 'две пятых'
    assert fraction_to_words(Fraction(17, 5)) == 'три и две пятых'
    assert fraction_to_words(Fraction(5)) == 'пять'


def test_run_calc(monkeypatch, capsys):
    answers = iter(['два плюс три', 'нет'])
    monkeypatch.setattr('builtins.input', lambda _: next(answers))

    run_calc()

    output = capsys.readouterr().out
    assert 'Итог: пять' in output
    assert 'Пока!' in output


def test_run_calc_after_error(monkeypatch, capsys):
    answers = iter(['яблоко плюс три', 'да', 'два плюс три', 'нет'])
    monkeypatch.setattr('builtins.input', lambda _: next(answers))

    run_calc()

    output = capsys.readouterr().out
    assert 'Ошибка: Неизвестное число: яблоко' in output
    assert 'Итог: пять' in output
    assert 'Пока!' in output

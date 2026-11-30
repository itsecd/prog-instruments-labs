"""Unit tests for the questionnaire filter (lab 6)."""

import runpy
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import Mock

import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "main.py"
SPEC = spec_from_file_location("lab6_questionnaires", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
app = module_from_spec(SPEC)
SPEC.loader.exec_module(app)




def test_parse_fields_strips_spaces_ignores_unlabelled_lines() -> None:
    form = [" Имя :  Анна  ", "Пол: Женский", "Комментарий: день: вечер", "неполная строка"]
    assert app.parse_fields(form) == {
        "Имя": "Анна",
        "Пол": "Женский",
        "Комментарий": "день: вечер",
    }



def test_parse_fields_last_duplicate_value_wins() -> None:
    assert app.parse_fields(["Имя: Анна", "Имя: Алина"]) == {"Имя": "Алина"}



def test_form_matches_when_fields_have_different_order() -> None:
    assert app.form_is_correct(["Город: Самара", "Пол: ж", "Имя: Анна"])



def test_parse_forms_groups_records_and_skips_blank_lines() -> None:
    lines = [
        "1)\n", "Имя: Анна\n", "Пол: Женский\n", "\n", "2)\n",
        "Имя: Борис\n", "Пол: Мужской\n", "\n",
    ]
    assert app.parse_forms(lines) == [
        ["Имя: Анна", "Пол: Женский"],
        ["Имя: Борис", "Пол: Мужской"],
    ]



def test_parse_forms_empty_file_returns_no_records() -> None:
    assert app.parse_forms([]) == []



def test_read_forms_reads_utf8_records(tmp_path: Path) -> None:
    source = tmp_path / "questionnaires.txt"
    source.write_text("1)\nИмя: Алина\nПол: ж\n", encoding="utf-8")
    assert app.read_forms(str(source)) == [["Имя: Алина", "Пол: ж"]]



def test_save_forms_preserves_original_text_format(tmp_path: Path) -> None:
    output = tmp_path / "selected.txt"
    app.save_forms([["Имя: Анна", "Пол: Женский"], ["Имя: Алина", "Пол: ж"]], str(output))
    assert output.read_text(encoding="utf-8") == (
        "Имя: Анна\nПол: Женский\n\nИмя: Алина\nПол: ж\n\n"
    )


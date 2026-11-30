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



@pytest.fixture
def sample_forms() -> list[list[str]]:
    """Independent, minimal questionnaires for selection tests."""
    return [
        ["Имя: Анна", "Пол: Женский", "Город: Самара"],
        ["Имя: Борис", "Пол: Мужской", "Город: Казань"],
        ["Пол: ж", "Имя: Алина", "Город: Уфа"],
        ["Имя: анна", "Пол: Женский"],
    ]



@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Анна", True),
        ("А", True),
        ("Алёна", True),
        ("Алина", True),
        ("анна", False),
        ("Мария", False),
        ("АNНА", False),
        ("Анна1", False),
        ("", False),
    ],
)
def test_name_validation(name: str, expected: bool) -> None:
    assert app.is_name_correct(name) is expected



@pytest.mark.parametrize(
    ("gender", "expected"),
    [
        ("Ж", True),
        ("ж", True),
        ("Женский", True),
        ("женский", True),
        ("Мужской", False),
        ("ЖЕНСКИЙ", False),
        (" женский", False),
        ("", False),
    ],
)
def test_gender_validation(gender: str, expected: bool) -> None:
    assert app.is_female(gender) is expected



@pytest.mark.parametrize(
    "form",
    [
        ["Имя: Анна", "Город: Самара"],
        ["Пол: Женский", "Город: Самара"],
        ["Имя: Анна", "Пол: Мужской"],
        [],
    ],
)
def test_form_rejects_missing_or_unsuitable_fields(form: list[str]) -> None:
    assert app.form_is_correct(form) is False



def test_parse_forms_skips_empty_record_and_keeps_last_incomplete_record() -> None:
    assert app.parse_forms(["1)", "2)", "Имя: Анна", "3)", "Пол: ж"]) == [
        ["Имя: Анна"], ["Пол: ж"]
    ]



def test_select_forms_keeps_only_matching_records(sample_forms: list[list[str]]) -> None:
    assert app.select_forms(sample_forms) == [sample_forms[0], sample_forms[2]]



def test_process_file_returns_count_and_writes_filtered_records(tmp_path: Path) -> None:
    source = tmp_path / "input.txt"
    output = tmp_path / "output.txt"
    source.write_text(
        "1)\nИмя: Анна\nПол: Женский\n\n"
        "2)\nИмя: Борис\nПол: Мужской\n\n"
        "3)\nПол: ж\nИмя: Алина\n",
        encoding="utf-8",
    )
    count = app.process_file(str(source), str(output))
    assert (count, output.read_text(encoding="utf-8")) == (
        2,
        "Имя: Анна\nПол: Женский\n\nПол: ж\nИмя: Алина\n\n",
    )



def test_read_forms_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        app.read_forms(str(tmp_path / "missing.txt"))



def test_main_passes_output_argument_to_processor(monkeypatch: pytest.MonkeyPatch) -> None:
    processor = Mock(return_value=3)
    monkeypatch.setattr(app, "process_file", processor)
    app.main(["input.txt", "--output", "result.txt"])
    processor.assert_called_once_with("input.txt", "result.txt")



def test_main_prints_result_with_default_output(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(app, "process_file", lambda *_: 5)
    app.main(["input.txt"])
    assert capsys.readouterr().out == "5\n"



def test_main_requires_input_filename() -> None:
    with pytest.raises(SystemExit) as exc:
        app.main([])
    assert exc.value.code == 2



def test_python_entry_point_processes_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise the __main__ guard with actual file I/O, not subprocess state."""
    source = tmp_path / "forms.txt"
    output = tmp_path / "result.txt"
    source.write_text("1)\nИмя: Анна\nПол: ж\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [str(MODULE_PATH), str(source), "-o", str(output)])
    runpy.run_path(str(MODULE_PATH), run_name="__main__")
    assert (capsys.readouterr().out, output.read_text(encoding="utf-8")) == (
        "1\n", "Имя: Анна\nПол: ж\n\n"
    )


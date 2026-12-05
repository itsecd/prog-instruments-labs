"""Модульные тесты для decrypt_task2."""

import json
from pathlib import Path

import pytest

import decrypt_task2 as dec


def test_frequency_analysis_empty_text() -> None:
    assert dec.frequency_analysis_all("") == {}


def test_frequency_analysis_counts_relative_frequencies() -> None:
    freq = dec.frequency_analysis_all("aab")
    assert freq["a"] == pytest.approx(2 / 3)
    assert freq["b"] == pytest.approx(1 / 3)


def test_display_char_replaces_space_only() -> None:
    assert dec.display_char(" ") == "_"
    assert dec.display_char("а") == "а"


def test_format_freq_lines_sorted_and_limited() -> None:
    lines = dec.format_freq_lines({"а": 0.1, "б": 0.5, " ": 0.3}, top_n=2)
    assert lines == ["б : 0.500000", "_ : 0.300000"]


def test_get_freq_lines_uses_ciphertext_frequencies() -> None:
    assert dec.get_freq_lines("ааб", top_n=1) == ["а : 0.666667"]


def test_get_rus_freq_lines_starts_with_space() -> None:
    assert dec.get_rus_freq_lines(top_n=1) == ["_ : 0.128675"]


def test_get_mapping_lines_formats_assigned_and_empty() -> None:
    assert dec.get_mapping_lines({"б": None, "а": "о"}) == ["а -> о", "б : "]


def test_apply_substitutions_replaces_only_assigned_symbols() -> None:
    assert dec.apply_substitutions("абв", {"а": "x", "б": None}) == "xбв"


def test_build_reverse_key_fills_unassigned_letters_with_themselves() -> None:
    reverse_key = dec.build_reverse_key({"Х": "о"})
    assert reverse_key["о"] == "Х"
    assert reverse_key["а"] == "а"
    assert reverse_key[" "] == " "


def test_parse_assignment_valid() -> None:
    assert dec.parse_assignment("Х=О") == ("Х", "о")


def test_parse_assignment_underscore_means_space() -> None:
    assert dec.parse_assignment("_=и") == (" ", "и")
    assert dec.parse_assignment("Х=_") == ("Х", " ")


def test_parse_assignment_empty_right_part_clears_substitution() -> None:
    assert dec.parse_assignment("Х=") == ("Х", "")


@pytest.mark.parametrize(
    "command",
    ["нет", "ab=о", "Х=ZZ", "Х=Ё"],
)
def test_parse_assignment_invalid_returns_error_message(command: str) -> None:
    assert isinstance(dec.parse_assignment(command), str)


def test_apply_assignment_sets_and_clears(capsys: pytest.CaptureFixture[str]) -> None:
    subst_map: dec.SubstMap = {"Х": None}
    dec.apply_assignment(subst_map, "Х", "о")
    assert subst_map["Х"] == "о"
    dec.apply_assignment(subst_map, "Х", "")
    assert subst_map["Х"] is None
    assert "больше не заменяется" in capsys.readouterr().out


def test_print_three_columns_pads_shorter_columns(capsys: pytest.CaptureFixture[str]) -> None:
    dec.print_three_columns(["a"], ["b", "c"], [], width1=3, width2=3)
    lines = capsys.readouterr().out.splitlines()
    assert lines == ["a   | b   | ", "    | c   | "]


def test_save_json_writes_cyrillic_without_escaping(tmp_path: Path) -> None:
    path = tmp_path / "data.json"
    dec.save_json(str(path), {"а": "б"})
    assert json.loads(path.read_text(encoding="utf-8")) == {"а": "б"}
    assert "а" in path.read_text(encoding="utf-8")


def test_load_text_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        dec.load_text(str(tmp_path / "missing.txt"))

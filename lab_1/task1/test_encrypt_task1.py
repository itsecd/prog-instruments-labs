"""Модульные тесты для encrypt_task1."""

from pathlib import Path

import pytest

import encrypt_task1 as enc
from constants import RUS_ALPHABET


def test_preprocess_keeps_only_russian_letters_and_space() -> None:
    assert enc.preprocess("Привет, Мир! 1 A") == "привет мир  "


def test_preprocess_empty_string() -> None:
    assert enc.preprocess("") == ""


def test_repeat_key_repeats_and_truncates() -> None:
    assert enc.repeat_key("аб", 5) == "абаба"
    assert enc.repeat_key("абвг", 2) == "аб"


def test_repeat_key_empty_key_uses_default_letter() -> None:
    assert enc.repeat_key("", 3) == "ааа"


def test_get_permutation_order_sorts_indices_by_key_chars() -> None:
    assert enc.get_permutation_order("кеа") == [2, 1, 0]


def test_get_permutation_order_is_stable_for_equal_chars() -> None:
    assert enc.get_permutation_order("аба") == [0, 2, 1]


def test_apply_permutation_columns() -> None:
    matrix = [["а", "б", "в"], ["г", "д", "е"]]
    assert enc.apply_permutation(matrix, [2, 0, 1], "cols") == [
        ["в", "а", "б"],
        ["е", "г", "д"],
    ]


def test_apply_permutation_rows() -> None:
    matrix = [["а", "б"], ["в", "г"], ["д", "е"]]
    assert enc.apply_permutation(matrix, [2, 0, 1], "rows") == [
        ["д", "е"],
        ["а", "б"],
        ["в", "г"],
    ]


def test_apply_permutation_empty_matrix() -> None:
    assert enc.apply_permutation([], [], "cols") == []


def test_encrypt_block_known_value() -> None:
    assert enc.encrypt_block("абвгдежз", 2, 4, "вдба", "ба") == "зждегваб"


def test_encrypt_block_is_permutation_of_input() -> None:
    block = "абвгдежзийклмноп"
    result = enc.encrypt_block(block, 4, 4, "ключ", "ряд")
    assert len(result) == len(block)
    assert sorted(result) == sorted(block)


def test_encrypt_text_pads_last_block_with_alphabet_letters() -> None:
    result = enc.encrypt_text("абвгд", 2, 3, "ключ", "ряд")
    assert len(result) == 6
    assert set(result) <= set(RUS_ALPHABET)


def test_encrypt_text_full_blocks_have_exact_length() -> None:
    plaintext = "абвгдежзийклмноп"
    assert len(enc.encrypt_text(plaintext, 2, 4, "ключ", "ряд")) == len(plaintext)


def test_encrypt_text_zero_block_size_raises() -> None:
    with pytest.raises(ValueError, match="не может быть нулевым"):
        enc.encrypt_text("абв", 0, 3, "ключ", "ряд")


def test_save_and_load_text_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "data.txt"
    enc.save_text(str(path), "привет")
    assert enc.load_text(str(path)) == "привет"


def test_load_text_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        enc.load_text(str(tmp_path / "missing.txt"))


def test_save_key_writes_parameters(tmp_path: Path) -> None:
    path = tmp_path / "key.txt"
    enc.save_key(str(path), 5, 7, "столбец", "строка")
    assert path.read_text(encoding="utf-8") == (
        "ROWS=5\nCOLS=7\nKEY_COLS=столбец\nKEY_ROWS=строка\n"
    )

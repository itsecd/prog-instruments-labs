"""Тесты проверки анкет и телефонных номеров."""

from pathlib import Path

import pytest

import lab1_var18 as app


def profile(number: int, contact: str) -> str:
    """Составляет анкету из семи строк."""
    return (
        f"{number})\nИмя: Анна\nФамилия: Орлова\nВозраст: 20\n"
        f"Город: Самара\nПол: Ж\nНомер телефона или email: {contact}"
    )


@pytest.mark.parametrize(
    "phone", ["89001234567", "8 (900) 123-45-67", " +7 900 123 45 67 "]
)
def test_valid_phone(phone: str) -> None:
    """Принимает поддерживаемые форматы."""
    assert app.is_valid_phone(phone)


@pytest.mark.parametrize(
    "phone", ["", "8900123456", "890012345678", "+19001234567", "8.900.123.45.67"]
)
def test_invalid_phone(phone: str) -> None:
    """Отклоняет неверную длину, префикс и разделители."""
    assert not app.is_valid_phone(phone)


def test_parse_profiles() -> None:
    """Пропускает заголовок, пустые строки и неполную анкету."""
    full = profile(1, "123")
    text = f"Список\n\n{full}\n\n2)\nИмя: Иван"
    assert app.parse_profiles(text) == [full.splitlines()]


def test_filter_contacts() -> None:
    """Оставляет в списке ошибок только анкету с неверным телефоном."""
    contacts = ["anna@example.org", "123", "89001234567"]
    rows = [profile(i, value).splitlines() for i, value in enumerate(contacts, 1)]
    assert app.find_invalid_phones(rows) == [rows[1]]


def test_read_utf8(tmp_path: Path) -> None:
    """Читает кириллицу из файла UTF-8."""
    path = tmp_path / "input.txt"
    path.write_bytes("Анкета".encode("utf-8"))
    assert app.read_file(path) == "Анкета"


def test_missing_file(tmp_path: Path) -> None:
    """Сообщает имя отсутствующего файла."""
    with pytest.raises(FileNotFoundError, match=r"missing\.txt не найден"):
        app.read_file(tmp_path / "missing.txt")


def test_save_file(tmp_path: Path) -> None:
    """Записывает результат в UTF-8."""
    path = tmp_path / "output.txt"
    app.save_to_file(path, "Анкета")
    assert path.read_bytes() == "Анкета".encode("utf-8")


def test_mixed_profiles(tmp_path: Path) -> None:
    """Проверяет статистику и сохранение только корректной анкеты."""
    source = tmp_path / "input.txt"
    output = tmp_path / "output.txt"
    valid = profile(1, "89001234567")
    source.write_text(valid + "\n\n" + profile(2, "123"), encoding="utf-8")
    assert app.process_profiles(source, output) == (2, 1, 1)
    assert output.read_text(encoding="utf-8") == valid


def test_valid_file_unchanged(tmp_path: Path) -> None:
    """Сохраняет исходное форматирование при отсутствии ошибок."""
    source = tmp_path / "input.txt"
    output = tmp_path / "output.txt"
    text = profile(1, "+79001234567") + "\n\n"
    source.write_text(text, encoding="utf-8")
    assert app.process_profiles(source, output) == (1, 0, 1)
    assert output.read_text(encoding="utf-8") == text

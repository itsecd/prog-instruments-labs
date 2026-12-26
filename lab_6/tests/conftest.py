"""Общие входные данные. Для каждого теста pytest создаёт свой каталог."""

import pytest


@pytest.fixture
def anna():
    return "1)\nФамилия: Мирова\nИмя: Анна\nПол: ж"


@pytest.fixture
def ivan():
    return "2)\nИмя: Иван\nПол: М"


@pytest.fixture
def paths(tmp_path, anna, ivan):
    source = tmp_path / "исходные анкеты.txt"
    source.write_text(f"{anna}\n\n{ivan}", encoding="utf-8-sig")
    return source, tmp_path / "результат.txt"

from pathlib import Path

from lab1 import find_moscow, read_file, save_data


def test_find_moscow() -> None:
    data = "Имя: Иван\nГород: Москва\n\nИмя: Анна\nГород: Казань"
    result = find_moscow(data)

    assert len(result) == 1
    assert "Иван" in result[0]


def test_find_moscow_with_prefix() -> None:
    assert len(find_moscow("Город: г. Москва")) == 1


def test_find_moscow_no_matches() -> None:
    assert find_moscow("Город: Самара") == []


def test_find_moscow_empty() -> None:
    assert find_moscow("") == []


def test_read_file(tmp_path: Path) -> None:
    path = tmp_path / "input.txt"
    path.write_text("Город: Москва", encoding="utf-8")

    assert read_file(str(path)) == "Город: Москва"


def test_save_data(tmp_path: Path) -> None:
    path = tmp_path / "output.txt"
    save_data(["Город: Москва"], str(path))

    assert path.read_text(encoding="utf-8") == "Город: Москва\n\n"

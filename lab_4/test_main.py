from pathlib import Path

from lab_4.main import (
    find_candidates_by_phone_number,
    read_file,
    split_candidates,
    write_file,
)


def test_split_candidates_basic() -> None:
    raw = "Имя: Иван\nНомер телефона или email: +7 927 111 22 33\n\nИмя: Анна\nНомер телефона или email: 89031112233"
    result = split_candidates(raw)
    assert len(result) == 2
    assert "Иван" in result[0]
    assert "Анна" in result[1]


def test_find_candidates_matches_valid_formats() -> None:
    candidates = [
        "Имя: Иван\nНомер телефона или email: +7 (927) 123-45-67",
        "Имя: Петр\nНомер телефона или email: 8 927 123 45 67",
        "Имя: Анна\nНомер телефона или email: 89271234567",
        "Имя: Олег\nНомер телефона или email: +7 903 123-45-67",
        "Имя: Нина\nНомер телефона или email: nina@mail.ru",
        "Имя: Без поля",
    ]
    found = find_candidates_by_phone_number(candidates, "927")
    assert len(found) == 3
    assert "Иван" in found[0]
    assert "Петр" in found[1]
    assert "Анна" in found[2]


def test_read_and_write_file(tmp_path: Path) -> None:
    sample_file = tmp_path / "out.txt"
    data = ["Анкета 1", "Анкета 2"]
    write_file(str(sample_file), data)

    content = read_file(str(sample_file))
    assert "Анкета 1" in content
    assert "Анкета 2" in content
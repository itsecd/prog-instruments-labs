import os
import pytest
import const
from generator import generate_bits, write_to_file


# --- Поведение generate_bits ---

def test_generate_bits_default_length():
    """Длина по умолчанию должна совпадать с BLOCK_SIZE-кратным значением (128)."""
    bits = generate_bits()
    assert len(bits) == 128
    assert set(bits).issubset({"0", "1"})


def test_generate_bits_returns_string():
    """Функция возвращает именно str, а не, например, bytes или список."""
    assert isinstance(generate_bits(16), str)


def test_generate_bits_uses_random_source(mocker):
    """Проверяем, что функция действительно обращается к random.randint, а не возвращает константу."""
    mock_randint = mocker.patch("generator.random.randint", return_value=1)
    bits = generate_bits(5)
    assert bits == "11111"
    assert mock_randint.call_count == 5
    mock_randint.assert_any_call(0, 1)


@pytest.mark.parametrize("length", [0, 1, 8, 64, 128, 256])
def test_generate_bits_length(length):
    bits = generate_bits(length)
    assert len(bits) == length
    assert all(c in "01" for c in bits)


@pytest.mark.parametrize("bad_length", [-1, -100])
def test_generate_bits_negative(bad_length):
    """Отрицательная длина не должна порождать исключение и возвращает пустую строку."""
    assert generate_bits(bad_length) == ""


def test_generate_bits_distribution_sanity():
    """Статистическая проверка: на большой выборке доля единиц близка к 0.5."""
    bits = generate_bits(10_000)
    ones = bits.count("1")
    assert 0.45 < ones / len(bits) < 0.55


# --- Поведение write_to_file (реальная ФС через tmp_path) ---

def test_write_to_file_creates_file(tmp_path):
    target = tmp_path / "out.txt"
    write_to_file(str(target), "0101")
    assert target.exists()
    assert target.read_text() == "0101"


def test_write_to_file_overwrites(tmp_path):
    """Повторная запись должна полностью заменять содержимое, а не дописывать."""
    target = tmp_path / "out.txt"
    write_to_file(str(target), "11111111")
    write_to_file(str(target), "00")
    assert target.read_text() == "00"


def test_write_to_file_empty_string(tmp_path):
    target = tmp_path / "empty.txt"
    write_to_file(str(target), "")
    assert target.exists()
    assert target.read_text() == ""


def test_write_to_file_unicode(tmp_path):
    target = tmp_path / "uni.txt"
    write_to_file(str(target), "привет 0101")
    assert target.read_text(encoding="utf-8") == "привет 0101"


def test_write_to_file_invalid_directory_raises(tmp_path):
    """Запись в несуществующий каталог должна приводить к FileNotFoundError."""
    target = tmp_path / "no_such_dir" / "out.txt"
    with pytest.raises(FileNotFoundError):
        write_to_file(str(target), "0101")


def test_write_to_file_closes_file(tmp_path):
    """После выхода из функции файл должен быть закрыт (можно удалить/переименовать)."""
    target = tmp_path / "closed.txt"
    write_to_file(str(target), "0101")
    # На Windows незакрытый файл нельзя удалить — это косвенная проверка закрытия.
    os.remove(target)
    assert not target.exists()


# --- Мок-вариант (сохраняем изоляцию ФС) ---

def test_write_to_file_with_mock(mocker):
    mock_open = mocker.patch("builtins.open", mocker.mock_open())
    write_to_file("dummy.txt", "0101")
    mock_open.assert_called_once_with("dummy.txt", "w")
    handle = mock_open()
    handle.write.assert_called_once_with("0101")


# --- Интеграционный тест: генерация + запись ---

def test_generate_and_write_roundtrip(tmp_path):
    target = tmp_path / "bits.txt"
    bits = generate_bits(64)
    write_to_file(str(target), bits)
    assert target.read_text() == bits
    assert len(target.read_text()) == 64

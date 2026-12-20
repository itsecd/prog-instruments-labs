import pytest
import const
from generator import generate_bits, write_to_file

#Тесты для const.py

def test_p_value():
    """Проверка порога значимости"""
    assert const.P_VALUE == 0.01
    assert 0 < const.P_VALUE < 1

def test_block_size():
    """Проверка размера блока"""
    assert const.BLOCK_SIZE == 8
    assert isinstance(const.BLOCK_SIZE, int)

def test_pi_length():
    """Проверка количества вероятностей"""
    assert len(const.PI) == 4
    assert sum(const.PI) == pytest.approx(1.0)

def test_source_files_list():
    """Проверка списка исходных файлов"""
    assert "Cpp.txt" in const.SOURCE_FILES
    assert "Java.txt" in const.SOURCE_FILES
    assert "Python.txt" in const.SOURCE_FILES
    assert len(const.SOURCE_FILES) == 3

def test_output_file_name():
    """Проверка имени выходного файла"""
    assert const.OUTPUT_FILE == "result.txt"

#  Нетривиальный тест 1: Параметризация (проверка разных длин)

@pytest.mark.parametrize("length", [0, 1, 8, 64, 128, 256])
def test_generate_bits_length(length):
    """Параметризованная проверка: генерируется ровно length битов"""
    bits = generate_bits(length)
    assert len(bits) == length
    assert all(c in "01" for c in bits)

@pytest.mark.parametrize("bad_length", [-1, -100])
def test_generate_bits_negative(bad_length):
    """Параметризованная проверка: отрицательная длина должна давать пустую строку"""
    # В зависимости от реализации, random.randint с отрицательным range может вызвать ошибку
    bits = generate_bits(bad_length)
    assert bits == ""

# Нетривиальный тест 2: Мок (изоляция файловой системы)

def test_write_to_file_with_mock(mocker):
    """
    Использование мока для проверки того, что write_to_file вызывает open с правильными аргументами.
    Не создаёт реальных файлов.
    """
    mock_open = mocker.patch("builtins.open", mocker.mock_open())
    write_to_file("dummy.txt", "0101")
    mock_open.assert_called_once_with("dummy.txt", "w")
    handle = mock_open()
    handle.write.assert_called_once_with("0101")

  #Дополнительный тест (граничный случай)

def test_generate_bits_content():
    """Проверка, что сгенерированная строка содержит только 0 и 1"""
    bits = generate_bits(100)
    assert set(bits).issubset({"0", "1"})
import os
import math
import csv
from pathlib import Path
from typing import Optional

from scipy.special import gammaincc

SEQUENCE_LENGTH = 128  # длина последовательности по заданию
BLOCK_LENGTH = 8  # длина блока в тесте Longest Run of Ones
BLOCK_COUNT = SEQUENCE_LENGTH // BLOCK_LENGTH
ALPHA = 0.01  # уровень значимости
RESULTS_FILE = "nist_results.csv"
SCRIPT_DIR = Path(__file__).resolve().parent

CATEGORY_PROBABILITIES = (0.2148, 0.3672, 0.2305, 0.1875)

FIELDNAMES = ("Source", "File", "Test", "P-Value", "Result")

TARGETS = (
    ("sequence_cpp.txt", "C++"),
    ("sequence_java.txt", "Java"),
)

def read_sequence(filename: str) -> Optional[str]:
    full_path = SCRIPT_DIR / filename
    try:
        data = full_path.read_text().strip()
    except (OSError, ValueError) as error:
        print(f"Ошибка чтения файла {filename}: {error}")
        return None
    
    if not data:
        print(f"Файл '{filename}' пуст!")
        return None
    if not all(c in "01" for c in data):
        print(f"Файл '{filename}' содержит не бинарные данные!")
        return None
    return data

def build_result_row(
    source: str,
    filename: str,
    test_name: str,
    p_value: str,
    status: str,
) -> dict:
    """Формирует строку отчёта о результате одного теста."""
    return {
        "Source": source,
        "File": filename,
        "Test": test_name,
        "P-Value": p_value,
        "Result": status,
    }

def monobit_test(sequence) -> float:
    """ Частотный побитовый тест """
    n = len(sequence)
    if n == 0:
        return 0.0
    s_obs = abs(sum(2 * int(bit) - 1 for bit in sequence)) / math.sqrt(n)
    p_value = math.erfc(s_obs / math.sqrt(2))
    return p_value


def runs_test(sequence) -> float:
    """ Тест на одинаковые подряд идущие биты """
    n = len(sequence)
    
    if n == 0:
        return 0.0
    
    share_of_ones = sum(int(bit) for bit in sequence) / n
    
    if abs(share_of_ones - 0.5) >= 2 / math.sqrt(n):
        print("Условие однородности НЕ выполнено! Возвращаем P-value = 0")
        return 0.0
    
    transitions = sum(a != b for a, b in zip(sequence, sequence[1:]))
    
    expected_value = 2 * n * share_of_ones * (1 - share_of_ones )
    numerator = abs(transitions - expected_value)
    denominator = 2 * math.sqrt(2 * n) * share_of_ones * (1 - share_of_ones)
    
    if denominator == 0:
        print("Знаменатель равен 0! Возвращаем P-value = 0")
        return 0.0
    
    return math.erfc(numerator / denominator)

def longest_run_ones_test(sequence) -> float:
    """ Тест на самую длинную последовательность единиц в блоке """
    
    # Счетчики категорий v_0, v_1, v_2, v_3
    counts = [0] * len(CATEGORY_PROBABILITIES)

    for i in range(BLOCK_COUNT):
            block = sequence[i * BLOCK_LENGTH:(i + 1) * BLOCK_LENGTH]

    for i in range(BLOCK_COUNT):
        block_start = i * BLOCK_LENGTH 
        block_end = block_start + BLOCK_LENGTH 
        block = sequence[block_start:block_end]
        
        max_run = 0
        current_run = 0
        
        # Поиск самой длинной серии единиц в блоке
        for bit in block:
            if bit == '1':
                current_run += 1
                if current_run > max_run:
                    max_run = current_run
            else:
                current_run = 0
        
        counts[max(min(max_run, len(CATEGORY_PROBABILITIES)) - 1, 0)] += 1

    # Расчет Хи-квадрат
    # chi_sq = sum( (v_i - N*pi_i)^2 / (N*pi_i) )
    chi_sq = sum(
        (observed - BLOCK_COUNT * probability) ** 2 / (BLOCK_COUNT * probability)
        for observed, probability in zip(counts, CATEGORY_PROBABILITIES)
    )
    
    # формула для p_value = igamc * ( 3\2, (X^2\)2 )
    a = 3 / 2
    x = chi_sq / 2
    p_value = gammaincc(a, x)
    
    return p_value

TESTS = (
    ("Monobit Frequency", monobit_test),
    ("Runs Test", runs_test),
    ("Longest Run of Ones", longest_run_ones_test),
)

def run_single_test_set(filename, label, results_list, alpha: float = ALPHA) -> None:
    """Запускает тесты для одного файла и добавляет результаты в список"""
    seq = read_sequence(filename)
    
    if seq is None:
        # Добавляет запись об ошибке в результаты
        results_list.append(
            build_result_row(label, filename, "FILE_ERROR", "N/A", "FAIL")
        )
        return
    
    print(f"\n--- Обработка: {label} ({filename}) ---")
    
    for test_name, test_func in TESTS:
        try:
            p_val = test_func(seq)
            status = "PASS" if p_val >= alpha else "FAIL"
            
            print(f"{test_name}: P-Value = {p_val:.6f} [{status}]")
            results_list.append(
                build_result_row(label, filename, test_name, f"{p_val:.6f}", status)
            )
        except ValueError as error:
            print(f"Ошибка при выполнении теста {test_name}: {error}")
            results_list.append(
                build_result_row(label, filename, test_name, "ERROR", "FAIL")
            )

def save_results_to_csv(results: list, output_filename: str = RESULTS_FILE) -> None:
    """Сохраняет список результатов в CSV файл"""
    full_path = SCRIPT_DIR / output_filename
    try:
        with open(full_path, mode='w', newline='', encoding='utf-8') as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(results)
        
        print(f"\nРезультаты успешно сохранены в файл: {full_path}")
    except OSError  as error:
        print(f"\nНе удалось сохранить CSV: {error}")

def main() -> None:
    """Запускает тесты для всех последовательностей и сохраняет отчёт."""
    all_results = []
    for filename, label in TARGETS:
        run_single_test_set(filename, label, all_results)
    save_results_to_csv(all_results)
    print("\nРабота завершена.")

if __name__ == "__main__":
    main()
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

TARGETS = (
    ("sequence_cpp.txt", "C++"),
    ("sequence_java.txt", "Java"),
)

def get_script_dir():
    return os.path.dirname(os.path.abspath(__file__))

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

def longest_run_ones_test(sequence):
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

def run_single_test_set(filename, label, results_list, alpha: float = ALPHA):
    """Запускает тесты для одного файла и добавляет результаты в список"""
    print(f"\n--- Обработка: {label} ({filename}) ---")
    seq = read_sequence(filename)
    
    if seq is None:
        # Добавляет запись об ошибке в результаты
        results_list.append({
            "Source": label,
            "File": filename,
            "Test": "FILE_ERROR",
            "P-Value": "N/A",
            "Result": "FAIL"
        })
        return

    for test_name, test_func in TESTS:
        try:
            p_val = test_func(seq)
            status = "PASS" if p_val >= alpha else "FAIL"
            
            result_entry = {
                "Source": label,
                "File": filename,
                "Test": test_name,
                "P-Value": f"{p_val:.6f}",
                "Result": status,
            }
            results_list.append(result_entry)
            
            print(f"{test_name}: P-Value = {p_val:.6f} [{status}]")
            
        except Exception as e:
            print(f"Ошибка при выполнении теста {test_name}: {e}")
            results_list.append({
                "Source": label,
                "File": filename,
                "Test": test_name,
                "P-Value": "ERROR",
                "Result": "FAIL"
            })

def save_results_to_csv(results_list, output_filename=RESULTS_FILE):
    """Сохраняет список результатов в CSV файл"""
    full_path = SCRIPT_DIR / output_filename
    
    if not results_list:
        print("\nНет данных для сохранения в CSV.")
        return

    fieldnames = ["Source", "File", "Test", "P-Value", "Result"]
    
    try:
        with open(full_path, mode='w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results_list)
        
        print(f"\nРезультаты успешно сохранены в файл: {full_path}")
    except Exception as e:
        print(f"\nНе удалось сохранить CSV: {e}")

if __name__ == "__main__":
    all_results = []

    for filename, label in TARGETS:
        run_single_test_set(filename, label, all_results)

    # Сохранение в CSV
    save_results_to_csv(all_results)
    
    print("\nРабота завершена.")
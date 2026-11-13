import math

import numpy as np
from scipy.special import gammaincc

# Параметры теста на самую длинную серию единиц (NIST SP 800-22, n = 128).
RUN_BLOCK_SIZE = 8
RUN_CATEGORIES = 4
RUN_DEGREES_OF_FREEDOM = 3
RUN_EXPECTED_PROBABILITIES = {1: 0.2148, 2: 0.3672, 3: 0.2305, 4: 0.1875}

# Параметры спектрального теста.
SPECTRAL_PEAK_SHARE = 0.95
SPECTRAL_THRESHOLD_ALPHA = 1 - SPECTRAL_PEAK_SHARE

# Предварительное условие теста на серии: |pi - 1/2| < tau, tau = 2 / sqrt(n).
RUNS_PRETEST_FACTOR = 2


def load_bit_sequence(filepath: str) -> str:
    """
    Читает битовую последовательность из текстового файла.

    :param filepath: путь к файлу с последовательностью из 0 и 1
    :return: последовательность без пробельных символов по краям
    """
    with open(filepath, encoding="utf-8") as file:
        return file.read().strip()


def frequency_test(bit_sequence: str) -> float:
    """
    Частотный побитовый тест.

    :param bit_sequence: строка из символов 0 и 1
    :return: P-значение теста
    """
    sequence_length = len(bit_sequence)

    if sequence_length == 0:
        return 0.0

    ones_count = bit_sequence.count("1")
    zeros_count = bit_sequence.count("0")

    deviation = abs(ones_count - zeros_count)
    s_statistic = deviation / math.sqrt(sequence_length)

    p_value = math.erfc(s_statistic / math.sqrt(2))
    return p_value


def bit_test(bit_sequence: str) -> float:
    """
    Тест на одинаковые подряд идущие биты.

    :param bit_sequence: строка из символов 0 и 1
    :return: P-значение теста
    """
    sequence_length = len(bit_sequence)

    ones_probability = bit_sequence.count("1") / sequence_length

    pretest_limit = RUNS_PRETEST_FACTOR / math.sqrt(sequence_length)
    if abs(ones_probability - 0.5) >= pretest_limit:
        return 0.0

    transitions_count = 0
    for i in range(sequence_length - 1):
        if bit_sequence[i] != bit_sequence[i + 1]:
            transitions_count += 1

    numerator = abs(
        transitions_count
        - 2 * sequence_length * ones_probability * (1 - ones_probability)
    )
    denominator = (
        2
        * math.sqrt(2 * sequence_length)
        * ones_probability
        * (1 - ones_probability)
    )

    p_value = math.erfc(numerator / denominator)
    return p_value


def count_max_runs(bit_sequence: str) -> dict:
    """
    Распределяет блоки по длине самой длинной серии единиц в них.

    :param bit_sequence: строка из символов 0 и 1
    :return: словарь «категория -> число блоков»
    """
    runs_distribution = {1: 0, 2: 0, 3: 0, 4: 0}

    for i in range(0, len(bit_sequence), RUN_BLOCK_SIZE):
        block = bit_sequence[i : i + RUN_BLOCK_SIZE]

        max_run_length = 0
        current_run_length = 0

        for bit in block:
            if bit == "1":
                current_run_length += 1
                if current_run_length > max_run_length:
                    max_run_length = current_run_length
            else:
                current_run_length = 0

        if max_run_length <= 1:
            runs_distribution[1] += 1
        elif max_run_length == 2:
            runs_distribution[2] += 1
        elif max_run_length == 3:
            runs_distribution[3] += 1
        elif max_run_length >= 4:
            runs_distribution[4] += 1

    return runs_distribution


def calculate_chi_square(runs_counts: dict) -> float:
    """
    Вычисляет статистику хи-квадрат для распределения серий.

    :param runs_counts: результат count_max_runs
    :return: значение статистики хи-квадрат
    """
    blocks_count = sum(runs_counts.values())
    chi_square_stat = 0.0

    for category in range(1, RUN_CATEGORIES + 1):
        expected_count = (
            blocks_count * RUN_EXPECTED_PROBABILITIES[category]
        )
        chi_square_stat += (
            (runs_counts[category] - expected_count) ** 2
        ) / expected_count

    return chi_square_stat


def len_one_test(bit_sequence: str) -> float:
    """
    Тест на самую длинную последовательность единиц в блоке.

    :param bit_sequence: строка из символов 0 и 1
    :return: P-значение теста
    """
    runs_counts = count_max_runs(bit_sequence)
    chi_square_stat = calculate_chi_square(runs_counts)

    p_value = gammaincc(RUN_DEGREES_OF_FREEDOM / 2, chi_square_stat / 2)
    return p_value


def spectral_test(bit_sequence: str) -> float:
    """
    Спектральный тест (дискретное преобразование Фурье).

    :param bit_sequence: строка из символов 0 и 1
    :return: P-значение теста
    """
    sequence_length = len(bit_sequence)

    bipolar_sequence = np.array([2 * int(bit) - 1 for bit in bit_sequence])

    fft_result = np.fft.fft(bipolar_sequence)
    magnitudes = np.abs(fft_result)[: sequence_length // 2]

    threshold = np.sqrt(
        np.log(1 / SPECTRAL_THRESHOLD_ALPHA) * sequence_length
    )

    expected_peaks = SPECTRAL_PEAK_SHARE * sequence_length / 2
    observed_peaks = np.sum(magnitudes < threshold)

    z_score = (observed_peaks - expected_peaks) / np.sqrt(
        sequence_length
        * SPECTRAL_PEAK_SHARE
        * SPECTRAL_THRESHOLD_ALPHA
        / 4
    )

    p_value = math.erfc(np.abs(z_score) / np.sqrt(2))

    return p_value


def main() -> None:
    cpp_output = load_bit_sequence("output_cpp.txt")
    python_output = load_bit_sequence("output_py.txt")
    java_output = load_bit_sequence("output_java.txt")

    print("Тесты:\n")

    print("C++:\n")
    print(f"Частотный тест: {frequency_test(cpp_output)}\n")
    print(f"Тест на серии бит: {bit_test(cpp_output)}\n")
    print(f"Тест на максимальную серию единиц: {len_one_test(cpp_output)}\n")
    print(f"Спектральный тест: {spectral_test(cpp_output)}\n")

    print("Python:\n")
    print(f"Частотный тест: {frequency_test(python_output)}\n")
    print(f"Тест на серии бит: {bit_test(python_output)}\n")
    print(
        f"Тест на максимальную серию единиц: {len_one_test(python_output)}\n"
    )
    print(f"Спектральный тест: {spectral_test(python_output)}\n")

    print("Java:\n")
    print(f"Частотный тест: {frequency_test(java_output)}\n")
    print(f"Тест на серии бит: {bit_test(java_output)}\n")
    print(f"Тест на максимальную серию единиц: {len_one_test(java_output)}\n")
    print(f"Спектральный тест: {spectral_test(java_output)}\n")


if __name__ == "__main__":
    main()

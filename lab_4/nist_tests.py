import math
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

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


def load_bit_sequence(filepath: str | Path) -> str:
    """
    Читает битовую последовательность из текстового файла.

    :param filepath: путь к файлу с последовательностью из 0 и 1
    :return: последовательность без пробельных символов по краям
    :raises ValueError: если файл пуст или содержит что-то кроме 0 и 1
    """
    with open(filepath, encoding="utf-8") as file:
        bit_sequence = file.read().strip()

    if not bit_sequence:
        raise ValueError(f"Файл {filepath} не содержит последовательности")
    if set(bit_sequence) - {"0", "1"}:
        raise ValueError(f"В файле {filepath} есть символы, кроме 0 и 1")
    return bit_sequence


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
    zeros_count = sequence_length - ones_count

    s_statistic = abs(ones_count - zeros_count) / math.sqrt(sequence_length)
    return math.erfc(s_statistic / math.sqrt(2))


def bit_test(bit_sequence: str) -> float:
    """
    Тест на одинаковые подряд идущие биты.

    :param bit_sequence: строка из символов 0 и 1
    :return: P-значение теста
    """
    sequence_length = len(bit_sequence)

    if sequence_length == 0:
        return 0.0

    ones_probability = bit_sequence.count("1") / sequence_length

    pretest_limit = RUNS_PRETEST_FACTOR / math.sqrt(sequence_length)
    if abs(ones_probability - 0.5) >= pretest_limit:
        return 0.0

    transitions_count = sum(
        current != following
        for current, following in pairwise(bit_sequence)
    )

    variance_factor = ones_probability * (1 - ones_probability)
    numerator = abs(
        transitions_count - 2 * sequence_length * variance_factor
    )
    denominator = 2 * math.sqrt(2 * sequence_length) * variance_factor

    p_value = math.erfc(numerator / denominator)
    return p_value


def longest_run_of_ones(block: str) -> int:
    """
    Находит длину самой длинной серии единиц в блоке.

    :param block: строка из символов 0 и 1
    :return: длина серии, 0 если единиц нет
    """
    return max((len(run) for run in block.split("0")), default=0)


def count_max_runs(bit_sequence: str) -> dict[int, int]:
    """
    Распределяет блоки по длине самой длинной серии единиц в них.

    Блоки с серией 0 или 1 попадают в категорию 1, а с серией не короче
    RUN_CATEGORIES — в последнюю категорию.

    :param bit_sequence: строка из символов 0 и 1
    :return: словарь «категория -> число блоков»
    """
    runs_distribution = dict.fromkeys(range(1, RUN_CATEGORIES + 1), 0)

    for start in range(0, len(bit_sequence), RUN_BLOCK_SIZE):
        block = bit_sequence[start : start + RUN_BLOCK_SIZE]
        run_length = longest_run_of_ones(block)
        category = min(max(run_length, 1), RUN_CATEGORIES)
        runs_distribution[category] += 1

    return runs_distribution


def calculate_chi_square(runs_counts: dict[int, int]) -> float:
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


BASE_DIR = Path(__file__).resolve().parent

SEQUENCE_FILES = {
    "C++": BASE_DIR / "output_cpp.txt",
    "Python": BASE_DIR / "output_py.txt",
    "Java": BASE_DIR / "output_java.txt",
}

TESTS: dict[str, Callable[[str], float]] = {
    "Частотный тест": frequency_test,
    "Тест на серии бит": bit_test,
    "Тест на максимальную серию единиц": len_one_test,
    "Спектральный тест": spectral_test,
}


def run_all_tests(bit_sequence: str) -> dict[str, float]:
    """
    Прогоняет последовательность через все тесты из TESTS.

    :param bit_sequence: строка из символов 0 и 1
    :return: словарь «название теста -> P-значение»
    """
    return {name: float(test(bit_sequence)) for name, test in TESTS.items()}


def main() -> None:
    """Запускает все тесты для каждой сгенерированной последовательности."""
    print("Тесты:\n")

    for language, path in SEQUENCE_FILES.items():
        print(f"{language}:\n")
        results = run_all_tests(load_bit_sequence(path))
        for test_name, p_value in results.items():
            print(f"{test_name}: {p_value}\n")


if __name__ == "__main__":
    main()

import random
from pathlib import Path

SEQUENCE_LENGTH = 128
OUTPUT_FILE = Path(__file__).resolve().parent / "output_py.txt"


def generate_bits(length: int, rng: random.Random) -> str:
    """
    Генерирует псевдослучайную битовую последовательность.

    :param length: количество бит
    :param rng: генератор случайных чисел (передаётся снаружи,
        чтобы результат можно было воспроизвести фиксированным seed)
    :return: строка из символов 0 и 1
    """
    return "".join(str(rng.randint(0, 1)) for _ in range(length))


def write_to_file(filename: str | Path, bits: str) -> None:
    """
    Записывает последовательность в текстовый файл.

    :param filename: путь к выходному файлу
    :param bits: строка из символов 0 и 1
    """
    with open(filename, "w", encoding="utf-8") as file:
        file.write(bits)


def main() -> None:
    """Генерирует последовательность и сохраняет её в output_py.txt."""
    bits = generate_bits(SEQUENCE_LENGTH, random.Random())
    write_to_file(OUTPUT_FILE, bits)


if __name__ == "__main__":
    main()

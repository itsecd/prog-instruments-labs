import argparse
import filecmp
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import cryptography

from symmetric_encryption import decrypt_file_seed, encrypt_file_seed


DATA = Path("profiling/data")
ORIGINAL = DATA / "original.bin"
ENCRYPTED = DATA / "encrypted.bin"
RECOVERED = DATA / "recovered.bin"
KEY = b"k" * 16


def encrypt() -> None:
    """
    Шифрует подготовленный тестовый файл
    """
    if not encrypt_file_seed(str(ORIGINAL), str(ENCRYPTED), KEY):
        raise RuntimeError("Encryption failed")


def prepare(size_mib: int) -> None:
    """
    Создаёт исходный и зашифрованный тестовые файлы
    :param size_mib: Размер исходного файла в МиБ
    """

    DATA.mkdir(parents=True, exist_ok=True)
    block = bytes(range(256)) * 4096
    with ORIGINAL.open("wb") as file:
        for _ in range(size_mib):
            file.write(block)
    encrypt()


def decrypt() -> None:
    """
    Расшифровывает подготовленный файл без генерации данных
    """

    if not decrypt_file_seed(str(ENCRYPTED), str(RECOVERED), KEY):
        raise RuntimeError("Decryption failed")


def verify() -> None:
    """
    Проверяет побайтовое совпадение исходного и выходного файлов
    """

    filecmp.clear_cache()
    if not filecmp.cmp(ORIGINAL, RECOVERED, shallow=False):
        raise RuntimeError("Recovered file differs from original")


def benchmark(repeats: int) -> None:
    """
    Измеряет время расшифрования без включения профайлера
    :param repeats: Количество измеряемых запусков
    """

    print(f"Python: {platform.python_version()}")
    print(f"cryptography: {cryptography.__version__}")
    print(f"Platform: {platform.platform()}")
    print(f"Input: {ORIGINAL.stat().st_size} bytes")
    durations = []
    for _ in range(repeats):
        start = perf_counter()
        decrypt()
        durations.append(perf_counter() - start)
        verify()
    for index, duration in enumerate(durations, start=1):
        print(f"Run {index}: {duration:.6f} s")
    print(f"Median: {median(durations):.6f} s")
    print("Verification: OK")


def main() -> None:
    """
    Запускает выбранный сценарий профилирования
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=("prepare", "roundtrip", "decrypt", "benchmark",
                 "line", "memory", "verify"),
    )
    parser.add_argument("--size-mib", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.size_mib < 1 or args.repeats < 1:
        parser.error("Size and repeats must be positive")

    if args.mode == "prepare":
        prepare(args.size_mib)
    elif args.mode == "roundtrip":
        encrypt()
        decrypt()
    elif args.mode == "decrypt":
        decrypt()
    elif args.mode == "benchmark":
        benchmark(args.repeats)
    elif args.mode == "line":
        from line_profiler import LineProfiler

        profiler = LineProfiler()
        result = profiler(decrypt_file_seed)(
            str(ENCRYPTED), str(RECOVERED), KEY,
        )
        if not result:
            raise RuntimeError("Decryption failed")
        profiler.print_stats()
    elif args.mode == "memory":
        from memory_profiler import profile

        result = profile(decrypt_file_seed)(
            str(ENCRYPTED), str(RECOVERED), KEY,
        )
        if not result:
            raise RuntimeError("Decryption failed")
    else:
        verify()


if __name__ == "__main__":
    main()

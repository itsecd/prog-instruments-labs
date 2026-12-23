"""Замер времени и пиковой памяти шифрования и дешифрования файла."""

import argparse
import cProfile
import pstats
import tempfile
import time
import tracemalloc
from pathlib import Path

from tdes_crypto import decrypt_file_3des, encrypt_file_3des


def measure(label: str, func, *args: object) -> None:
    tracemalloc.start()
    started = time.perf_counter()
    func(*args)
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(
        f"{label}: {elapsed:.3f} с, "
        f"пик памяти {peak / 1024 / 1024:.1f} МБ"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Профайлинг 3DES на файле заданного размера"
    )
    parser.add_argument("--size-mb", type=int, default=20)
    parser.add_argument("--cprofile", action="store_true")
    args = parser.parse_args()

    key = bytes(range(24))
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        source = folder / "input.bin"
        encrypted = folder / "encrypted.bin"
        decrypted = folder / "decrypted.bin"
        data = b"x" * (args.size_mb * 1024 * 1024)
        source.write_bytes(data)
        del data

        if args.cprofile:
            profiler = cProfile.Profile()
            profiler.runcall(
                encrypt_file_3des, str(source), str(encrypted), key
            )
            pstats.Stats(profiler).sort_stats("tottime").print_stats(12)
            return

        print(f"Файл: {args.size_mb} МБ")
        measure(
            "Шифрование",
            encrypt_file_3des,
            str(source),
            str(encrypted),
            key,
        )
        measure(
            "Дешифрование",
            decrypt_file_3des,
            str(encrypted),
            str(decrypted),
            key,
        )


if __name__ == "__main__":
    main()

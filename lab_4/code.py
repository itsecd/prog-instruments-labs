"""Шифр простой подстановки и обработка текстового файла."""

import argparse
import json
import random
from pathlib import Path
from typing import Mapping, Optional

ALPHABET = "АБВГДЕЖЗИЙКЛМОПРСТУФХЦЧШЩЪЫЬЭЮЯ "


def create_substitution_key(rng: Optional[random.Random] = None) -> dict[str, str]:
    """Создаёт перестановку алфавита, используя переданный генератор."""
    shuffled = list(ALPHABET)
    (rng if rng is not None else random).shuffle(shuffled)
    return dict(zip(ALPHABET, shuffled))


def _substitute(text: str, key: Mapping[str, str]) -> str:
    """Заменяет известные символы, остальные оставляет без изменений."""
    return "".join(key.get(char, char) for char in text)


def encrypt_text(text: str, key: Mapping[str, str]) -> str:
    """Шифрует текст, предварительно приводя его к верхнему регистру."""
    return _substitute(text.upper(), key)


def decrypt_text(text: str, key: Mapping[str, str]) -> str:
    """Дешифрует текст без изменения регистра неизвестных символов."""
    reverse_key = {value: char for char, value in key.items()}
    return _substitute(text, reverse_key)


def process_file(input_path: Path, output_dir: Path, seed: int = 42) -> None:
    """Шифрует файл, проверяет результат и сохраняет текст и ключ."""
    original = input_path.read_text(encoding="utf-8")
    print(f"Исходный текст: {len(original)} символов")
    key = create_substitution_key(random.Random(seed))
    encrypted = encrypt_text(original, key)
    if decrypt_text(encrypted, key) != original.upper():
        raise RuntimeError("Ошибка при проверке дешифрования")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "original_task1.txt").write_text(original, encoding="utf-8")
    (output_dir / "encrypted_task1.txt").write_text(encrypted, encoding="utf-8")
    (output_dir / "key_task1.json").write_text(
        json.dumps(key, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print("Проверка дешифровки успешна")


def main(
    input_path: Path = Path("Природа.txt"),
    output_dir: Path = Path("."),
    seed: int = 42,
) -> None:
    process_file(input_path, output_dir, seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Шифр простой подстановки")
    parser.add_argument("input", nargs="?", type=Path, default=Path("Природа.txt"))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.input, args.output_dir, args.seed)

import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import code as cipher


class CipherTests(unittest.TestCase):
    def test_round_trip_and_unknown_characters(self):
        random.seed(42)
        key = cipher.create_substitution_key()
        text = "Привет, Ёж! 123\n"
        encrypted = cipher.encrypt_text(text, key)
        self.assertEqual(cipher.decrypt_text(encrypted, key), text.upper())
        self.assertIn("Ё", encrypted)
        self.assertIn("123\n", encrypted)

    def test_key_is_permutation(self):
        key = cipher.create_substitution_key()
        self.assertEqual(set(key), set(cipher.ALPHABET))
        self.assertEqual(set(key.values()), set(cipher.ALPHABET))

    def test_process_file_uses_custom_paths_without_changing_global_rng(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "input.txt"
            output_dir = root / "results"
            input_path.write_text("Тест!", encoding="utf-8")
            random.seed(123)
            state = random.getstate()
            with patch("builtins.print"):
                cipher.process_file(input_path, output_dir, seed=7)
            self.assertEqual(random.getstate(), state)
            key = json.loads((output_dir / "key_task1.json").read_text(encoding="utf-8"))
            encrypted = (output_dir / "encrypted_task1.txt").read_text(encoding="utf-8")
            self.assertEqual(cipher.decrypt_text(encrypted, key), "ТЕСТ!")

    def test_failed_verification_raises_even_without_assert(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "input.txt"
            input_path.write_text("Тест", encoding="utf-8")
            with patch.object(cipher, "decrypt_text", return_value="wrong"):
                with patch("builtins.print"), self.assertRaises(RuntimeError):
                    cipher.process_file(input_path, root / "out")
            self.assertFalse((root / "out").exists())

    def test_main_writes_expected_files(self):
        text = "Привет, мир!\n"
        old_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                Path("Природа.txt").write_text(text, encoding="utf-8")
                with patch("builtins.print"):
                    cipher.main()
                original = Path("original_task1.txt").read_text(encoding="utf-8")
                encrypted = Path("encrypted_task1.txt").read_text(encoding="utf-8")
                key = json.loads(Path("key_task1.json").read_text(encoding="utf-8"))
                self.assertEqual(original, text)
                self.assertEqual(cipher.decrypt_text(encrypted, key), text.upper())
                rng = random.Random(42)
                shuffled = list(cipher.ALPHABET)
                rng.shuffle(shuffled)
                self.assertEqual(key, dict(zip(cipher.ALPHABET, shuffled)))
            finally:
                os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()

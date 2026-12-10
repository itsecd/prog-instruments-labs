"""Compare the optimized implementation with the original substitution rules."""
import importlib.util
import random
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('cipher', Path(__file__).parents[1] / 'cipher.py')
cipher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cipher)


def reference(text, key):
    return ''.join(key.get(char, char) for char in text.upper())


class CipherTests(unittest.TestCase):
    def test_examples(self):
        key = dict(zip(cipher.ALPHABET, cipher.ALPHABET[::-1]))
        for text in ('', 'Привет, мир! Ёж 123', 'Straße café 🙂', 'абв АБВ\n'):
            with self.subTest(text=text):
                encrypted = cipher.encrypt_text(text, key)
                self.assertEqual(encrypted, reference(text, key))
                self.assertEqual(cipher.decrypt_text(encrypted, key), text.upper())

    def test_generated_inputs_and_keys(self):
        rng = random.Random(42)
        alphabet = cipher.ALPHABET + cipher.ALPHABET.lower() + 'Ёё!123🙂ß\n'
        for _ in range(50):
            shuffled = list(cipher.ALPHABET)
            rng.shuffle(shuffled)
            key = dict(zip(cipher.ALPHABET, shuffled))
            text = ''.join(rng.choices(alphabet, k=1000))
            encrypted = cipher.encrypt_text(text, key)
            self.assertEqual(encrypted, reference(text, key))
            self.assertEqual(cipher.decrypt_text(encrypted, key), text.upper())

    def test_partial_key_and_unmapped_characters(self):
        key = {'А': 'Б', 'Б': 'А'}
        text = 'абв🙂'
        encrypted = cipher.encrypt_text(text, key)
        self.assertEqual(encrypted, reference(text, key))
        self.assertEqual(cipher.decrypt_text(encrypted, key), text.upper())


if __name__ == '__main__':
    unittest.main()

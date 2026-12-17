import pytest
from hash_utils import generate_salt, calculate_hash
import re


def test_generate_salt():
    salt1 = generate_salt()
    salt2 = generate_salt()

    assert isinstance(salt1, str)
    assert len(salt1) == 32

    assert bool(re.fullmatch(r"[0-9a-f]+", salt1))
    assert salt1 != salt2


def test_calculate_hash_same_result():
    hash1 = calculate_hash('12345', 'a' * 32)
    hash2 = calculate_hash('12345', 'a' * 32)

    assert isinstance(hash1, str)
    assert len(hash1) == 64

    assert bool(re.fullmatch(r"[0-9a-f]+", hash1))
    assert hash1 == hash2


def test_calculate_hash_changes():
    original_hash = calculate_hash('12345', 'a' * 32)

    diff_password = calculate_hash('1234567', 'a' * 32)
    assert original_hash != diff_password

    diff_salt = calculate_hash('12345', 'b' * 32)
    assert original_hash != diff_salt

    without_salt = calculate_hash('12345')
    assert original_hash != without_salt


def test_calculate_hash_sha_256():
    result_hash = calculate_hash('')

    expected_hash_sha3_256 = 'a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a'
    assert result_hash == expected_hash_sha3_256
"""Тесты utils: pad/unpad."""
import os
import pytest
from src.utils import pad_data, unpad_data


class TestPadding:
    """Работа с ANSI X9.23 padding."""

    def test_pad_unpad_roundtrip(self):
        """Базовый round-trip: pad → unpad возвращает исходные данные."""
        data = b"test data for padding"
        padded = pad_data(data, 16)
        assert len(padded) % 16 == 0
        assert padded != data
        assert unpad_data(padded, 16) == data

    # === НЕПРИМИТИВНЫЙ ТЕСТ №1: параметризация ===
    @pytest.mark.parametrize(
        "data_len",
        [0, 1, 15, 16, 17, 31, 32, 100, 1024],
        ids=["empty", "1B", "15B", "16B", "17B", "31B", "32B", "100B", "1KB"],
    )
    def test_pad_unpad_various_sizes(self, data_len):
        """ПАРАМЕТРИЗОВАННЫЙ ТЕСТ: pad/unpad корректен для данных любого размера."""
        data = os.urandom(data_len)
        padded = pad_data(data, 16)
        assert len(padded) % 16 == 0
        assert len(padded) >= len(data) + 1  # минимум 1 байт padding
        assert unpad_data(padded, 16) == data
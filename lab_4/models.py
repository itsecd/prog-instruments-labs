"""Типы данных программы."""

from typing import NamedTuple

Profile = list[str]


class ProcessingStats(NamedTuple):
    """Итоги обработки файла с анкетами."""

    total: int
    invalid: int
    valid: int

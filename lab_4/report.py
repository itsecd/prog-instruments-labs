"""Вывод результатов обработки на экран."""

from pathlib import Path

from constants import SEPARATOR_WIDTH
from models import ProcessingStats, Profile
from profile_checker import get_contact


def print_invalid_profiles(profiles: list[Profile]) -> None:
    """Вывод анкет с некорректными телефонами на экран."""
    print("\nАНКЕТЫ С НЕКОРРЕКТНЫМИ НОМЕРАМИ ТЕЛЕФОНОВ:")
    print("=" * SEPARATOR_WIDTH)

    for number, profile in enumerate(profiles, 1):
        print(f"АНКЕТА #{number}:")
        for field in profile:
            print(f"  {field}")
        print("-" * SEPARATOR_WIDTH)


def print_error_details(profiles: list[Profile]) -> None:
    """Вывод некорректных номеров телефонов списком."""
    print("\nДЕТАЛИ НАЙДЕННЫХ ОШИБОК:")
    for number, profile in enumerate(profiles, 1):
        contact = get_contact(profile)
        if contact is not None:
            print(f"{number}. Некорректный номер телефона: {contact}")


def print_statistics(stats: ProcessingStats, output_file: Path) -> None:
    """Вывод итоговой статистики обработки."""
    print("\nСТАТИСТИКА ОБРАБОТКИ:")
    print(f"Всего анкет: {stats.total}")
    print(f"Некорректных: {stats.invalid}")
    print(f"Валидных: {stats.valid}")
    print(f"Результат сохранен в: {output_file}")

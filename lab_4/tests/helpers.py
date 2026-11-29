"""Вспомогательные функции для тестов."""

from constants import CONTACT_PREFIX


def make_profile(number: int, contact: str) -> list[str]:
    """Создаёт анкету из семи строк с заданным контактом."""
    return [
        f"{number})",
        "ФИО: Иванов Иван",
        "Дата рождения: 01.01.2000",
        "Город: Москва",
        f"{CONTACT_PREFIX} {contact}",
        "Образование: высшее",
        "Увлечения: чтение",
    ]


def join_profiles(profiles: list[list[str]], separator: str = "\n\n") -> str:
    """Склеивает анкеты в текст входного файла."""
    return separator.join("\n".join(profile) for profile in profiles)

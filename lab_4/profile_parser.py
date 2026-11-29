"""Разбор текста с анкетами и обратная сборка."""

from constants import PROFILE_HEADER_PATTERN, PROFILE_SIZE
from models import Profile


def split_into_lines(content: str) -> list[str]:
    """Разбивает текст на непустые строки без пробелов по краям.

    Args:
        content: Исходный текст

    Returns:
        Список непустых строк
    """
    stripped_lines = (line.strip() for line in content.split("\n"))
    return [line for line in stripped_lines if line]


def parse_profiles(content: str) -> list[Profile]:
    """Разбор анкет из текста.

    Args:
        content: Текст для разбора

    Returns:
        Список анкет, где каждая анкета - список строк
    """
    profiles: list[Profile] = []
    lines = split_into_lines(content)

    index = 0
    while index < len(lines):
        if PROFILE_HEADER_PATTERN.match(lines[index]):
            profile = lines[index : index + PROFILE_SIZE]
            if len(profile) == PROFILE_SIZE:
                profiles.append(profile)
            index += PROFILE_SIZE
        else:
            index += 1

    return profiles


def format_profiles(profiles: list[Profile]) -> str:
    """Собирает анкеты обратно в текст, разделяя их пустой строкой.

    Args:
        profiles: Список анкет

    Returns:
        Текст для записи в файл
    """
    return "\n\n".join("\n".join(profile) for profile in profiles)

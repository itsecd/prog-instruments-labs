"""Поиск анкет с некорректным контактным полем."""

from constants import CONTACT_PREFIX
from models import Profile
from validators import is_likely_email, is_valid_phone


def get_contact(profile: Profile) -> str | None:
    """Возвращает значение поля с телефоном или email.

    Args:
        profile: Анкета

    Returns:
        Значение поля без пробелов по краям или None, если поля нет
    """
    for line in profile:
        if line.startswith(CONTACT_PREFIX):
            return line.removeprefix(CONTACT_PREFIX).strip()
    return None


def is_invalid_profile(profile: Profile) -> bool:
    """Проверяет, что в анкете указан некорректный номер телефона.

    Анкеты без контактного поля и с email считаются корректными.

    Args:
        profile: Анкета

    Returns:
        True если номер телефона некорректен, иначе False
    """
    contact = get_contact(profile)
    if contact is None or is_likely_email(contact):
        return False
    return not is_valid_phone(contact)


def split_profiles(profiles: list[Profile]) -> tuple[list[Profile], list[Profile]]:
    """Разделяет анкеты на корректные и с некорректными телефонами.

    Args:
        profiles: Список анкет

    Returns:
        Кортеж (корректные анкеты, некорректные анкеты)
    """
    valid: list[Profile] = []
    invalid: list[Profile] = []
    for profile in profiles:
        (invalid if is_invalid_profile(profile) else valid).append(profile)
    return valid, invalid

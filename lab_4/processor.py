"""Основной сценарий обработки файла с анкетами."""

from pathlib import Path

from file_io import read_file, save_to_file
from models import ProcessingStats
from profile_checker import split_profiles
from profile_parser import format_profiles, parse_profiles
from report import print_error_details, print_invalid_profiles


def process_profiles(input_file: Path, output_file: Path) -> ProcessingStats:
    """Основная функция обработки профилей.

    Args:
        input_file: Путь к входному файлу
        output_file: Путь к выходному файлу

    Returns:
        Статистика: всего анкет, некорректных и валидных
    """
    content = read_file(input_file)
    profiles = parse_profiles(content)
    valid_profiles, invalid_profiles = split_profiles(profiles)

    if invalid_profiles:
        print_invalid_profiles(invalid_profiles)
        print_error_details(invalid_profiles)
        save_to_file(output_file, format_profiles(valid_profiles))
    else:
        save_to_file(output_file, content)
        print("Анкет с некорректными номерами телефонов не найдено.")

    return ProcessingStats(
        total=len(profiles),
        invalid=len(invalid_profiles),
        valid=len(valid_profiles),
    )

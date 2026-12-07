"""Конфигурация приложения - загрузка и сохранение настроек в JSON файлы"""
import os
import json
import logging

logger = logging.getLogger(__name__)


def crypto_config(config_file: str) -> dict:
    """Загружает криптографические константы из JSON файла."""
    if not os.path.exists(config_file):
        logger.error(f"Файл конфигурации не найден: {config_file}")
        raise FileNotFoundError(
            f"Файл {config_file} не найден. Создайте его согласно документации."
        )
    with open(config_file, 'r', encoding='utf-8') as f:
        logger.info(f"Конфигурация загружена из {config_file}")
        return json.load(f)


def settings(settings_file: str) -> dict:
    """Загружает пользовательские настройки из JSON файла."""
    if not os.path.exists(settings_file):
        logger.error(f"Файл настроек не найден: {settings_file}")
        raise FileNotFoundError(
            f"Файл {settings_file} не найден. Создайте его согласно документации."
        )
    with open(settings_file, 'r', encoding='utf-8') as f:
        logger.info(f"Настройки загружены из {settings_file}")
        return json.load(f)


def save_settings(settings_dict: dict, settings_file: str) -> None:
    """Сохраняет настройки путей в файл."""
    with open(settings_file, 'w', encoding='utf-8') as f:
        json.dump(settings_dict, f, indent=4, ensure_ascii=False)
    logger.info(f"Настройки сохранены в {settings_file}")
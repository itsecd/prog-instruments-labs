import argparse
import logging
import re

from logging_config import setup_logging

logger = logging.getLogger(__name__)


def parse_console() -> argparse.Namespace:
    """
    Парсер для аргументов в консоли
    """
    parser = argparse.ArgumentParser(description='Поиск анкет с корректными номерами телефонов')
    parser.add_argument("data_file", type=str, help="файл для чтения")
    parser.add_argument("result_file", type=str, help="файл для записи результатов")
    args = parser.parse_args()
    return args


def _mask_phone(phone: str) -> str:
    """
    Маскирует номер для логов: оставляет только последние две цифры.
    Используется исключительно для логирования.
    """
    digits = re.sub(r'\D', '', phone)
    return f"+7***...**{digits[-2:]}" if len(digits) >= 2 else "+7***...**"


def correct_numbers(text: str) -> list:
    """
    Извлекает анкеты с корректными номерами телефонов
    """
    profiles = re.split(r'\n\d+\)\s*\n', text.strip())
    pattern = r'(?:\+7|8)[\s\-]?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}'

    correct_profiles = []
    for index, profile in enumerate(profiles, 1):
        if not profile.strip():
            continue
        match = re.search(pattern, profile)
        if match:
            correct_profiles.append(profile.strip())
            logger.debug("Анкета #%d: найден корректный номер %s", index, _mask_phone(match.group()))

    return correct_profiles


def read_file(filename: str) -> str:
    """
    Читает содержимое файла
    """
    with open(filename, 'r', encoding='utf-8') as file:
        content = file.read()
    logger.info("Файл прочитан: %s, размер=%d байт", filename, len(content.encode('utf-8')))
    return content


def write_file(filename: str, profiles: list) -> None:
    """
    Записывает найденные анкеты в новый файл
    """
    with open(filename, 'w', encoding='utf-8') as file:
        file.write("АНКЕТЫ С КОРРЕКТНЫМИ НОМЕРАМИ ТЕЛЕФОНОВ\n")
        file.write("=" * 50 + "\n\n")

        for i, profile in enumerate(profiles, 1):
            file.write(f"{i})\n")
            file.write(profile)
            file.write("\n\n")
    logger.info("Результат записан: %s, анкет=%d", filename, len(profiles))


def count_total_profiles(text: str) -> int:
    """
    Подсчитывает общее количество анкет в файле
    """
    profiles = re.split(r'\n\d+\)\s*\n', text.strip())
    count = len([p for p in profiles if p.strip()])
    logger.debug("Распарсено анкет из текста: %d", count)
    return count


def main() -> None:
    args = parse_console()
    logger.info("Старт программы: входной файл=%s, выходной файл=%s", args.data_file, args.result_file)

    # чтение
    try:
        text = read_file(args.data_file)
    except FileNotFoundError:
        logger.exception("Файл не найден при чтении: %s", args.data_file)
        return
    except UnicodeDecodeError:
        logger.exception("Не удалось декодировать файл как UTF-8: %s", args.data_file)
        return
    except OSError:
        logger.exception("Ошибка ввода-вывода при чтении файла: %s", args.data_file)
        return

    # анализ 
    total_profiles = count_total_profiles(text)
    if total_profiles == 0:
        logger.warning(
            "В файле %s не найдено ни одной анкеты (пустой файл или неверный формат)",
            args.data_file,
        )

    correct_profiles = correct_numbers(text)
    if not correct_profiles:
        logger.warning(
            "Не найдено ни одной анкеты с корректным номером телефона (всего анкет: %d)",
            total_profiles,
        )

    # запись
    try:
        write_file(args.result_file, correct_profiles)
    except OSError:
        logger.exception("Ошибка записи результатов в файл: %s", args.result_file)
        return

    print("=" * 50)
    print("РЕЗУЛЬТАТЫ ПОИСКА:")
    print(f"Всего анкет в файле: {total_profiles}")
    print(f"Анкет с корректными номерами: {len(correct_profiles)}")
    print(f"Результаты сохранены в файл: {args.result_file}")
    print("=" * 50)


if __name__ == "__main__":
    setup_logging()
    main()
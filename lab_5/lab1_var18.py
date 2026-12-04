import re
import sys
import argparse
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import List, Tuple

logger = logging.getLogger(__name__)

LOG_FORMAT = '%(asctime)s | %(levelname)-8s | %(funcName)s:%(lineno)d | %(message)s'
LOG_LEVELS = ('DEBUG', 'INFO', 'WARNING', 'ERROR')
DEFAULT_LOG_FILE = Path('logs') / 'app.log'


def setup_logging(console_level: str, log_file: Path) -> None:
    """
    Настройка логирования: подробный лог в файл и краткий в консоль.

    Args:
        console_level: Уровень сообщений, выводимых в консоль (stderr)
        log_file: Путь к файлу лога (ротация: 1 МБ, 3 архивных копии)
    """
    formatter = logging.Formatter(LOG_FORMAT)

    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(formatter)

    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        log_file, maxBytes=1_000_000, backupCount=3, encoding='utf-8'
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    logging.basicConfig(
        level=logging.DEBUG, handlers=[console_handler, file_handler], force=True
    )


def mask_value(value: str) -> str:
    """Маскирует значение перед записью в лог (персональные данные)."""
    if len(value) <= 4:
        return '***'
    return f'{value[:2]}***{value[-2:]}'


def read_file(file_path: Path) -> str:
    """
    Чтение содержимого файла.
    
    Args:
        file_path: Путь к файлу для чтения
        
    Returns:
        Содержимое файла в виде строки
        
    Raises:
        FileNotFoundError: Если файл не найден
        IOError: При ошибках чтения файла
    """
    logger.info('Чтение файла: %s', file_path)
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        logger.debug('Прочитано %d символов из %s', len(content), file_path)
        return content
    except FileNotFoundError:
        logger.error('Файл не найден: %s', file_path)
        raise FileNotFoundError(f"Файл {file_path} не найден")
    except Exception as e:
        logger.exception('Не удалось прочитать файл %s', file_path)
        raise IOError(f"Ошибка при чтении файла {file_path}: {e}")


def save_to_file(file_path: Path, content: str) -> None:
    """
    Сохранение содержимого в файл.
    
    Args:
        file_path: Путь к файлу для сохранения
        content: Содержимое для сохранения
    """
    with open(file_path, 'w', encoding='utf-8') as file:
        file.write(content)
    logger.info('Результат сохранён в %s (%d символов)', file_path, len(content))


def is_likely_email(value: str) -> bool:
    """
    Определяет, похоже ли значение на email.
    
    Args:
        value: Значение для проверки
        
    Returns:
        True если значение похоже на email, иначе False
    """
    return bool(re.search(r'[a-zA-Z]', value))


def is_valid_phone(phone: str) -> bool:
    """
    Проверка валидности номера телефона.
    
    Args:
        phone: Номер телефона для проверки
        
    Returns:
        True если номер телефона валиден, иначе False
    """
    phone = phone.strip()
    cleaned_phone = re.sub(r'[\s\(\)\-\.]', '', phone)
    
    if not re.match(r'^(8|\+7)\d{10}$', cleaned_phone):
        return False
    
    phone_patterns = [
        r'^8\s?\(\d{3}\)\s?\d{3}[\-\s]?\d{2}[\-\s]?\d{2}$',
        r'^8\s?\d{3}[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}$',
        r'^8\d{10}$',
        r'^8\s?\d{3}\s?\d{3}\s?\d{2}\s?\d{2}$',
        r'^\+7\s?\(\d{3}\)\s?\d{3}[\-\s]?\d{2}[\-\s]?\d{2}$',
        r'^\+7\s?\d{3}[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}$',
        r'^\+7\d{10}$',
        r'^\+7\s?\d{3}\s?\d{3}\s?\d{2}\s?\d{2}$',
    ]
    
    return any(re.match(pattern, phone) for pattern in phone_patterns)


def parse_profiles(content: str) -> List[List[str]]:
    """
    Разбор анкет из текста.
    
    Args:
        content: Текст для разбора
        
    Returns:
        Список анкет, где каждая анкета - список строк
    """
    profiles = []
    lines = [line.strip() for line in content.split('\n') if line.strip()]
    
    i = 0
    while i < len(lines):
        if re.match(r'^\d+\)$', lines[i]):
            profile = lines[i:i+7]
            if len(profile) == 7:
                profiles.append(profile)
            else:
                logger.warning(
                    'Неполная анкета %s пропущена: %d строк из 7',
                    lines[i], len(profile)
                )
            i += 7
        else:
            i += 1
    
    logger.info('Разобрано анкет: %d', len(profiles))
    return profiles


def find_invalid_phones(profiles: List[List[str]]) -> List[List[str]]:
    """
    Поиск анкет с некорректными номерами телефонов.
    
    Args:
        profiles: Список анкет для проверки
        
    Returns:
        Список анкет с некорректными телефонами
    """
    invalid_profiles = []
    
    for profile in profiles:
        for line in profile:
            if line.startswith('Номер телефона или email:'):
                value = line.split(':', 1)[1].strip()
                
                if is_likely_email(value):
                    logger.debug(
                        'Анкета %s: контакт похож на email, телефон не проверяется',
                        profile[0]
                    )
                    break
                elif not is_valid_phone(value):
                    invalid_profiles.append(profile)
                    logger.warning(
                        'Анкета %s: некорректный номер телефона %s',
                        profile[0], mask_value(value)
                    )
                break
    
    logger.info(
        'Анкет с некорректными телефонами: %d из %d',
        len(invalid_profiles), len(profiles)
    )
    return invalid_profiles


def display_invalid_profiles(profiles: List[List[str]]) -> None:
    """Вывод анкет с некорректными телефонами на экран."""
    print("\nАНКЕТЫ С НЕКОРРЕКТНЫМИ НОМЕРАМИ ТЕЛЕФОНОВ:")
    print("=" * 60)
    
    for i, profile in enumerate(profiles, 1):
        print(f"АНКЕТА #{i}:")
        for field in profile:
            print(f"  {field}")
        print("-" * 60)


def process_profiles(input_file: Path, output_file: Path) -> Tuple[int, int, int]:
    """
    Основная функция обработки профилей.
    
    Args:
        input_file: Путь к входному файлу
        output_file: Путь к выходному файлу
        
    Returns:
        Кортеж (всего_анкет, некорректных_анкет, валидных_анкет)
    """
    logger.info('Начата обработка: %s -> %s', input_file, output_file)
    content = read_file(input_file)
    profiles = parse_profiles(content)
    invalid_profiles = find_invalid_phones(profiles)
    valid_profiles = [p for p in profiles if p not in invalid_profiles]
    
    if invalid_profiles:
        logger.info(
            'Некорректные анкеты (%d) будут исключены из результата',
            len(invalid_profiles)
        )
        display_invalid_profiles(invalid_profiles)
        
        print("\nДЕТАЛИ НАЙДЕННЫХ ОШИБОК:")
        for i, profile in enumerate(invalid_profiles, 1):
            for line in profile:
                if line.startswith('Номер телефона или email:'):
                    phone = line.split(':', 1)[1].strip()
                    print(f"{i}. Некорректный номер телефона: {phone}")
                    break
        
        valid_content = "\n\n".join("\n".join(p) for p in valid_profiles)
        save_to_file(output_file, valid_content)
    else:
        save_to_file(output_file, content)
        logger.info('Некорректных анкет нет, файл скопирован без изменений')
        print("Анкет с некорректными номерами телефонов не найдено.")
    
    logger.info(
        'Обработка завершена: всего %d, некорректных %d, валидных %d',
        len(profiles), len(invalid_profiles), len(valid_profiles)
    )
    return len(profiles), len(invalid_profiles), len(valid_profiles)


def main() -> None:
    """Основная функция программы."""
    parser = argparse.ArgumentParser(
        description='Проверка анкет на корректность номеров телефонов'
    )
    parser.add_argument('input_file', type=Path, help='Путь к входному файлу с анкетами')
    parser.add_argument('output_file', type=Path, help='Путь к выходному файлу')
    parser.add_argument(
        '--log-level', choices=LOG_LEVELS, default='WARNING',
        help='Уровень логов в консоли (в файл пишется всё, по умолчанию WARNING)'
    )
    parser.add_argument(
        '--log-file', type=Path, default=DEFAULT_LOG_FILE,
        help=f'Путь к файлу лога (по умолчанию {DEFAULT_LOG_FILE})'
    )
    
    args = parser.parse_args()
    setup_logging(args.log_level, args.log_file)
    logger.info('Запуск программы: %s', ' '.join(sys.argv[1:]))
    
    try:
        print(f"Чтение файла: {args.input_file}")
        total, invalid, valid = process_profiles(args.input_file, args.output_file)
        
        print(f"\nСТАТИСТИКА ОБРАБОТКИ:")
        print(f"Всего анкет: {total}")
        print(f"Некорректных: {invalid}")
        print(f"Валидных: {valid}")
        print(f"Результат сохранен в: {args.output_file}")
        
    except FileNotFoundError as e:
        print(f"Ошибка: {e}")
    except IOError as e:
        print(f"Ошибка ввода-вывода: {e}")
    except Exception as e:
        logger.exception('Неожиданная ошибка при обработке')
        print(f"Неожиданная ошибка: {e}")


if __name__ == "__main__":
    main()
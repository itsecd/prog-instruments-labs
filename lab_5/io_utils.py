"""Общие функции чтения и записи файлов и настройки логирования."""

import logging
import os
from logging.handlers import RotatingFileHandler

SPACE_LABEL = "[ПРОБЕЛ]"


def setup_logging():
    """Настраивает два обработчика: консоль (INFO) и файл с ротацией (DEBUG)."""
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.DEBUG,
        handlers=[
            logging.StreamHandler(),
            RotatingFileHandler(
                os.path.join(log_dir, "app.log"),
                maxBytes=100_000,
                backupCount=3,
                encoding="utf-8",
            ),
        ],
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # консоль показывает только INFO и выше, файл пишет всё
    logging.getLogger().handlers[0].setLevel(logging.INFO)


def get_data_dir():
    """Возвращает путь к папке с файлами данных."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(script_dir, "data")


def read_file(filename):
    """Читает содержимое файла из папки данных."""
    path = os.path.join(get_data_dir(), filename)
    logger = logging.getLogger(__name__)
    logger.info("Чтение файла: %s", filename)
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        logger.error("Файл не найден: %s", path)
        raise


def save_file(filename, content):
    """Записывает текст в файл в папке данных."""
    path = os.path.join(get_data_dir(), filename)
    logging.getLogger(__name__).debug(
        "Запись в файл: %s (%d симв.)", filename, len(content)
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def display_char(char):
    """Показывает пробел меткой, чтобы он был виден в файлах и в выводе."""
    return SPACE_LABEL if char == " " else char


def parse_char(text):
    """Возвращает символ по его записи из файла (метка обратно в пробел)."""
    return " " if text == SPACE_LABEL else text


def save_key(filename, key):
    """Записывает словарь замен в файл в формате: <символ> -> <буква>."""
    lines = [
        f"{display_char(orig)} -> {display_char(sub)}\n" for orig, sub in key.items()
    ]
    save_file(filename, "".join(lines))
    logging.getLogger(__name__).info(
        "Ключ замен сохранён: %s (%d замен)", filename, len(key)
    )


def load_key(filename):
    """Читает словарь замен из файла. None — файла нет, {} — замен в нём нет."""
    path = os.path.join(get_data_dir(), filename)
    logger = logging.getLogger(__name__)
    if not os.path.exists(path):
        logger.warning("Файл ключа отсутствует: %s", path)
        return None
    key = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if "->" in line:
                parts = line.split("->")
                if len(parts) == 2:
                    key[parse_char(parts[0].strip())] = parse_char(parts[1].strip())
    logger.info("Ключ замен загружен: %s (%d замен)", filename, len(key))
    return key

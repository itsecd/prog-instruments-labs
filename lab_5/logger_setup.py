"""Настройка логирования для криптографического приложения"""
import logging
import os


def setup_logger(name: str, log_file: str = None, level=logging.INFO) -> logging.Logger:
    """Создает и настраивает логгер."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Очистка старых хендлеров
    logger.handlers.clear()
    
    # Формат сообщений
    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Консольный вывод
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # Файловый вывод
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger
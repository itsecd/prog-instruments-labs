import argparse
import logging
import os
import random
import sys
from datetime import datetime

import cv2
import matplotlib.pyplot as plt
import numpy as np


def setup_logging(log_file=None):
    """
    Настройка системы логирования.
    
    Args:
        log_file (str, optional): Путь к файлу лога. Если None, логи только в консоль.
        
    Returns:
        logging.Logger: Настроенный логгер
    """
    logger = logging.getLogger('puzzle_creator')
    logger.setLevel(logging.DEBUG)
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def parse_arguments(logger):
    """
    Парсинг аргументов командной строки.
    
    Args:
        logger (logging.Logger): Логгер для записи событий
        
    Returns:
        argparse.Namespace: Распарсенные аргументы
    """
    parser = argparse.ArgumentParser(description='Создание паззла из изображения')
    parser.add_argument(
        '--input_image',
        required=True,
        help='Путь к исходному изображению'
    )
    parser.add_argument(
        '--output_dir',
        required=True,
        help='Папка для сохранения результатов'
    )
    parser.add_argument(
        '--output_filename',
        default='puzzle.jpg',
        help='Имя файла для сохранения паззла (по умолчанию: puzzle.jpg)'
    )
    parser.add_argument(
        '--log_file',
        default=None,
        help='Путь к файлу лога (опционально)'
    )
    
    args = parser.parse_args()
    logger.info("Аргументы командной строки: input_image=%s, output_dir=%s, output_filename=%s",
                args.input_image, args.output_dir, args.output_filename)
    
    return args


def load_image(image_path, logger):
    """
    Загрузка изображения.
    
    Args:
        image_path (str): Путь к изображению
        logger (logging.Logger): Логгер для записи событий
        
    Returns:
        numpy.ndarray: Загруженное изображение
        
    Raises:
        ValueError: Если изображение не удалось загрузить
    """
    logger.debug("Начало загрузки изображения: %s", image_path)
    
    if not os.path.exists(image_path):
        logger.error("Файл изображения не найден: %s", image_path)
        raise FileNotFoundError(f"Файл '{image_path}' не существует")
    
    image = cv2.imread(image_path)
    if image is None:
        logger.error("Не удалось загрузить изображение: %s", image_path)
        raise ValueError(f"Не удалось загрузить изображение '{image_path}'")
    
    logger.info("Изображение успешно загружено: %s", image_path)
    logger.debug("Размер загруженного изображения: %s", image.shape)
    
    return image


def create_puzzle(image, rows, cols, logger):
    """
    Создает паззл из изображения.
    
    Args:
        image (numpy.ndarray): Исходное изображение
        rows (int): Количество строк для разделения
        cols (int): Количество столбцов для разделения
        logger (logging.Logger): Логгер для записи событий
        
    Returns:
        numpy.ndarray: Изображение-паззл
        
    Note:
        Если изображение не делится нацело на rows/cols, 
        лишние пиксели будут обрезаны
    """
    logger.info("Создание паззла: %sx%s частей", rows, cols)
    height, width = image.shape[:2]
    logger.debug("Размеры исходного изображения: ширина=%s, высота=%s", width, height)
    
    total_pieces = rows * cols
    logger.debug("Общее количество частей паззла: %s", total_pieces)
    
    if height % rows != 0 or width % cols != 0:
        lost_height = height % rows
        lost_width = width % cols
        logger.warning(
            "Изображение не делится нацело на %sx%s. Будут потеряны пиксели: высота %s, ширина %s",
            rows, cols, lost_height, lost_width
        )
        logger.warning(
            "Рекомендуется использовать размеры, кратные %sx%s", rows, cols
        )
    
    part_height = height // rows
    part_width = width // cols
    logger.debug("Размер каждой части: %sx%s пикселей", part_width, part_height)
    
    pieces = []
    for i in range(rows):
        for j in range(cols):
            piece = image[
                i * part_height:(i + 1) * part_height,
                j * part_width:(j + 1) * part_width
            ]
            pieces.append(piece)
    
    logger.debug("Создано %s частей паззла", len(pieces))
    logger.info("Перемешивание частей паззла")
    random.shuffle(pieces)
    
    channels = image.shape[2] if len(image.shape) > 2 else 1
    puzzle = np.zeros((height, width, channels), dtype=np.uint8)
    piece_index = 0
    for i in range(rows):
        for j in range(cols):
            puzzle[
                i * part_height:(i + 1) * part_height,
                j * part_width:(j + 1) * part_width
            ] = pieces[piece_index]
            piece_index += 1
    
    logger.info("Паззл успешно создан (%sx%s частей)", rows, cols)
    return puzzle


def save_image(image, output_dir, filename, logger):
    """
    Сохраняет изображение в указанную директорию.
    
    Args:
        image (numpy.ndarray): Изображение для сохранения
        output_dir (str): Директория для сохранения
        filename (str): Имя файла
        logger (logging.Logger): Логгер для записи событий
        
    Raises:
        OSError: Если не удалось создать директорию или сохранить файл
    """
    logger.debug("Подготовка к сохранению: dir=%s, filename=%s", output_dir, filename)
    
    if not os.path.exists(output_dir):
        try:
            os.makedirs(output_dir)
            logger.info("Создана директория: %s", output_dir)
        except OSError as e:
            logger.error("Не удалось создать директорию '%s': %s", output_dir, e)
            raise OSError(f"Не удалось создать директорию '{output_dir}': {e}")

    output_path = os.path.join(output_dir, filename)
    logger.debug("Полный путь для сохранения: %s", output_path)

    try:
        success = cv2.imwrite(output_path, image)
        if not success:
            logger.error("Не удалось сохранить изображение: %s", output_path)
            raise OSError(f"Не удалось сохранить изображение '{output_path}'")
        logger.info("Изображение успешно сохранено: %s", output_path)
    except Exception as e:
        logger.error("Ошибка при сохранении '%s': %s", output_path, e)
        raise OSError(f"Ошибка при сохранении '{output_path}': {e}")


def display_images(original_image, puzzle_image, logger):
    """
    Отображает оригинальное изображение и паззл.
    
    Args:
        original_image (numpy.ndarray): Оригинальное изображение
        puzzle_image (numpy.ndarray): Изображение-паззл
        logger (logging.Logger): Логгер для записи событий
    """
    logger.info("Подготовка к отображению изображений")
    
    try:
        original_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        puzzle_rgb = cv2.cvtColor(puzzle_image, cv2.COLOR_BGR2RGB)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
        ax1.imshow(original_rgb)
        ax1.set_title('Оригинальное изображение')
        ax1.axis('off')
        ax2.imshow(puzzle_rgb)
        ax2.set_title('Пазл')
        ax2.axis('off')
        plt.tight_layout()
        logger.debug("График подготовлен для отображения")
        plt.show()
        logger.info("Изображения успешно отображены")
    except Exception as e:
        logger.error("Ошибка при отображении изображений: %s", e)
        raise


def print_image_info(image, logger):
    """
    Выводит информацию об изображении.
    
    Args:
        image (numpy.ndarray): Изображение для анализа
        logger (logging.Logger): Логгер для записи событий
    """
    height, width, channels = image.shape
    logger.info("Информация об изображении:")
    logger.info("  Размер: %s x %s пикселей", width, height)
    logger.info("  Количество каналов: %s", channels)
    logger.debug("  Тип данных: %s", image.dtype)
    logger.debug("  Общий размер в памяти: %s байт", image.nbytes)


def validate_dimensions(rows, cols, logger):
    """
    Проверяет корректность введенных размеров паззла.
    
    Args:
        rows (int): Количество строк
        cols (int): Количество столбцов
        logger (logging.Logger): Логгер для записи событий
        
    Raises:
        ValueError: Если значения некорректны
        TypeError: Если типы данных неверны
    """
    logger.debug("Валидация размеров: rows=%s, cols=%s", rows, cols)
    
    if not isinstance(rows, int) or not isinstance(cols, int):
        logger.error("Неверный тип данных: rows=%s, cols=%s", type(rows), type(cols))
        raise TypeError("Количество строк и столбцов должно быть целым числом")
    
    if rows <= 0 or cols <= 0:
        logger.error("Некорректные значения: rows=%s, cols=%s (должны быть > 0)", rows, cols)
        raise ValueError("Количество строк и столбцов должно быть больше нуля")
    
    if rows > 100 or cols > 100:
        logger.warning("Большие размеры паззла: %sx%s (максимум 100x100)", rows, cols)
        raise ValueError("Слишком большое количество частей (максимум 100x100)")
    
    logger.info("Размеры паззла валидны: %sx%s", rows, cols)


def main():
    """
    Основная функция программы.
    
    Загружает изображение, создает паззл и отображает результат.
    """
    temp_logger = logging.getLogger('puzzle_creator')
    temp_logger.setLevel(logging.DEBUG)
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    temp_logger.addHandler(handler)
    
    try:
        temp_logger.info("="*50)
        temp_logger.info("Запуск программы создания паззла")
        temp_logger.info("="*50)
        
        parser = argparse.ArgumentParser(description='Создание паззла из изображения')
        parser.add_argument('--input_image', required=True, help='Путь к исходному изображению')
        parser.add_argument('--output_dir', required=True, help='Папка для сохранения результатов')
        parser.add_argument('--output_filename', default='puzzle.jpg', help='Имя файла')
        parser.add_argument('--log_file', default=None, help='Путь к файлу лога')
        args = parser.parse_args()
        
        logger = setup_logging(args.log_file)
        
        if args.log_file:
            logger.info("Логирование также записывается в файл: %s", args.log_file)
        
        logger.info("Шаг 1: Загрузка изображения")
        original_image = load_image(args.input_image, logger)
        
        logger.info("Шаг 2: Анализ изображения")
        print_image_info(original_image, logger)
        
        logger.info("Шаг 3: Ввод параметров паззла")
        print("На сколько частей разбить изображение")
        rows_input = input()
        cols_input = input()
        
        try:
            rows = int(rows_input)
            cols = int(cols_input)
            logger.debug("Пользователь ввел: rows=%s, cols=%s", rows, cols)
        except ValueError as e:
            logger.error("Неверный формат ввода: rows='%s', cols='%s'", rows_input, cols_input)
            raise ValueError(f"Введите целые числа. Получено: rows='{rows_input}', cols='{cols_input}'")
        
        logger.info("Шаг 4: Валидация размеров")
        validate_dimensions(rows, cols, logger)
        
        logger.info("Шаг 5: Создание паззла")
        puzzle_image = create_puzzle(original_image, rows, cols, logger)
        
        logger.info("Шаг 6: Сохранение результата")
        save_image(puzzle_image, args.output_dir, args.output_filename, logger)
        
        logger.info("Шаг 7: Отображение результатов")
        display_images(original_image, puzzle_image, logger)
        
        logger.info("="*50)
        logger.info("Программа успешно завершена")
        logger.info("="*50)
        
    except FileNotFoundError as e:
        logger.error("❌ Ошибка: %s", e)
        sys.exit(1)
    except ValueError as e:
        logger.error("❌ Ошибка: %s", e)
        sys.exit(1)
    except OSError as e:
        logger.error("❌ Ошибка ввода-вывода: %s", e)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.warning("Программа прервана пользователем")
        sys.exit(0)
    except Exception as e:
        logger.critical("❌ Неожиданная ошибка: %s", e, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
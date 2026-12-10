#!/usr/bin/env python3
"""
Модуль для создания пазлов из изображений.
Разделяет изображение на N×N частей и собирает в случайном порядке.
"""

import logging
import os
import random
import sys
from logging.handlers import RotatingFileHandler
from math import isqrt
from pathlib import Path
from typing import Iterator, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_FILE = LOG_DIR / "puzzle.log"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
MAX_LOG_BYTES = 1_000_000
BACKUP_COUNT = 3

logger = logging.getLogger("puzzle")


def configure_logging() -> None:
    """Настраивает вывод логов в консоль и файл с ротацией."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=MAX_LOG_BYTES,
        backupCount=BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    logging.basicConfig(
        level=logging.INFO,
        handlers=[console_handler, file_handler],
        force=True,
    )


def tile_regions(
    n: int, tile_size: Tuple[int, int]
) -> Iterator[Tuple[slice, slice]]:
    """Возвращает срезы ячеек сетки слева направо и сверху вниз."""
    height, width = tile_size
    for row in range(n):
        for column in range(n):
            yield (
                slice(row * height, (row + 1) * height),
                slice(column * width, (column + 1) * width),
            )


class ImagePuzzle:
    """Создатель пазлов из изображений."""

    def __init__(self) -> None:
        """Инициализация создателя пазлов."""
        self.original = None
        self.puzzle = None
        self.tile_size = (0, 0)
        self.tile_count = 0

    def load_image(self, filepath: str) -> np.ndarray:
        """Загружает изображение из файла."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Файл не найден: {filepath}")

        img = cv2.imread(filepath)
        if img is None:
            raise ValueError(f"Не удалось загрузить изображение: {filepath}")

        self.original = img
        width, height = img.shape[1], img.shape[0]
        channels = img.shape[2]
        logger.info(
            "Загружено изображение %s: %dx%d пикселей, каналов: %d",
            filepath,
            width,
            height,
            channels,
        )
        return img

    def split_image(self, n: int) -> List[np.ndarray]:
        """Разрезает изображение на n x n частей."""
        height, width = self.original.shape[:2]
        tile_h = height // n
        tile_w = width // n

        self.tile_size = (tile_h, tile_w)
        self.tile_count = n * n

        tiles = [self.original[region] for region in tile_regions(n, self.tile_size)]

        logger.info(
            "Создано %d частей размером %dx%d",
            self.tile_count,
            tile_w,
            tile_h,
        )
        return tiles

    def shuffle_and_build(self, tiles: List[np.ndarray], n: int) -> np.ndarray:
        """Перемешивает и собирает части в новое изображение."""
        shuffled = tiles.copy()
        random.shuffle(shuffled)

        result = np.zeros_like(self.original)
        for index, region in enumerate(tile_regions(n, self.tile_size)):
            result[region] = shuffled[index]

        self.puzzle = result
        logger.info("Пазл собран из %d перемешанных частей", len(tiles))
        return result

    def save_result(self, output_dir: str, filename: str = "puzzle_result.jpg") -> str:
        """Сохраняет результат в директорию."""
        output_path = os.path.join(output_dir, filename)

        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
            logger.info("Создана директория %s", output_dir)

        if not cv2.imwrite(output_path, self.puzzle):
            raise IOError(f"Не удалось сохранить: {output_path}")
        logger.info("Изображение сохранено в %s", output_path)
        return output_path

    def show_comparison(self) -> None:
        """Показывает сравнение исходного и результата."""
        if self.original is None or self.puzzle is None:
            raise ValueError("Нет данных для отображения")

        side = isqrt(self.tile_count)
        panels = (
            (self.original, "Оригинальное изображение"),
            (self.puzzle, f"Пазл ({side}×{side})"),
        )
        _, axes = plt.subplots(1, 2, figsize=(14, 6))
        for axis, (image, title) in zip(axes, panels):
            axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            axis.set_title(title, fontsize=14)
            axis.axis("off")

        plt.suptitle('Сравнение: оригинал и пазл', fontsize=16)
        plt.tight_layout()
        plt.show()
        logger.info("Показано сравнение оригинала и пазла")


def get_n_from_user() -> int:
    """Запрашивает у пользователя количество делений."""
    while True:
        try:
            n = int(
                input("Введите количество частей для деления (например, 3 для 3×3): ")
            )
            if n < 2:
                logger.warning("Минимум 2 части. Попробуйте снова.")
            elif n > 20:
                logger.warning("Максимум 20 частей. Попробуйте снова.")
            else:
                logger.info("Выбрано количество частей: %d×%d", n, n)
                return n
        except ValueError:
            logger.warning("Введите целое число.")


def show_summary(input_path: str, output_dir: str, n: int) -> None:
    """Показывает сводку параметров."""
    logger.info("Параметры обработки:")
    logger.info("  Исходный файл: %s", input_path)
    logger.info("  Выходная директория: %s", output_dir)
    logger.info("  Количество частей: %d×%d", n, n)
    logger.info("  Всего частей: %d", n * n)


def get_args() -> Tuple[str, str]:
    """Получает аргументы командной строки."""
    if len(sys.argv) != 3:
        logger.error("Неверное количество аргументов: %d", len(sys.argv) - 1)
        print("Использование: python puzzle.py <input_image> <output_dir>")
        print("Пример: python puzzle.py photo.jpg ./results")
        sys.exit(1)

    return sys.argv[1], sys.argv[2]


def process_image(input_path: str, output_dir: str) -> None:
    """Создаёт, сохраняет и показывает пазл для указанного изображения."""
    logger.info("Начата обработка %s", input_path)
    puzzle_maker = ImagePuzzle()
    puzzle_maker.load_image(input_path)
    n = get_n_from_user()
    show_summary(input_path, output_dir, n)
    tiles = puzzle_maker.split_image(n)
    logger.info("Перемешивание и сборка частей...")
    puzzle_maker.shuffle_and_build(tiles, n)
    puzzle_maker.save_result(output_dir)
    puzzle_maker.show_comparison()
    logger.info("Обработка завершена успешно")


def main() -> None:
    """Основная функция программы."""
    configure_logging()
    logger.info("Логи записываются в %s", LOG_FILE)
    logger.info("Запуск приложения (Python %s)", sys.version.split()[0])
    try:
        input_path, output_dir = get_args()
        logger.info("Входной файл: %s", input_path)
        logger.info("Выходная директория: %s", output_dir)
        process_image(input_path, output_dir)
    except FileNotFoundError as e:
        logger.error("Ошибка файла: %s", e)
        sys.exit(1)
    except ValueError as e:
        logger.error("Ошибка значения: %s", e)
        sys.exit(1)
    except IOError as e:
        logger.error("Ошибка ввода-вывода: %s", e)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.warning("Процесс прерван пользователем")
        sys.exit(0)
    except Exception:
        logger.exception("Неожиданная ошибка")
        sys.exit(1)


if __name__ == "__main__":
    main()

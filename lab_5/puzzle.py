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
        print(f"Загружено изображение: {width}x{height} пикселей, {channels} каналов")
        return img

    def split_image(self, n: int) -> List[np.ndarray]:
        """Разрезает изображение на n x n частей."""
        height, width = self.original.shape[:2]
        tile_h = height // n
        tile_w = width // n

        self.tile_size = (tile_h, tile_w)
        self.tile_count = n * n

        tiles = [self.original[region] for region in tile_regions(n, self.tile_size)]

        print(f"Создано {self.tile_count} частей размером {tile_w}x{tile_h}")
        return tiles

    def shuffle_and_build(self, tiles: List[np.ndarray], n: int) -> np.ndarray:
        """Перемешивает и собирает части в новое изображение."""
        shuffled = tiles.copy()
        random.shuffle(shuffled)

        result = np.zeros_like(self.original)
        for index, region in enumerate(tile_regions(n, self.tile_size)):
            result[region] = shuffled[index]

        self.puzzle = result
        return result

    def save_result(self, output_dir: str, filename: str = "puzzle_result.jpg") -> str:
        """Сохраняет результат в директорию."""
        output_path = os.path.join(output_dir, filename)

        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
            print(f"Создана директория: {output_dir}")

        if not cv2.imwrite(output_path, self.puzzle):
            raise IOError(f"Не удалось сохранить: {output_path}")
        print(f"Изображение сохранено: {output_path}")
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


def get_n_from_user() -> int:
    """Запрашивает у пользователя количество делений."""
    while True:
        try:
            n = int(input("Введите количество частей для деления (например, 3 для 3×3): "))
            if n < 2:
                print("Минимум 2 части. Попробуйте снова.")
            elif n > 20:
                print("Максимум 20 частей. Попробуйте снова.")
            else:
                return n
        except ValueError:
            print("Введите целое число.")


def show_summary(input_path: str, output_dir: str, n: int) -> None:
    """Показывает сводку параметров."""
    print("\nПараметры обработки:")
    print(f"  Исходный файл: {input_path}")
    print(f"  Выходная директория: {output_dir}")
    print(f"  Количество частей: {n}×{n}")
    print(f"  Всего частей: {n * n}\n")


def get_args() -> Tuple[str, str]:
    """Получает аргументы командной строки."""
    if len(sys.argv) != 3:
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
    print("Перемешивание и сборка частей...")
    puzzle_maker.shuffle_and_build(tiles, n)
    puzzle_maker.save_result(output_dir)
    puzzle_maker.show_comparison()
    logger.info("Обработка завершена успешно")


def main() -> None:
    """Основная функция программы."""
    configure_logging()
    logger.info("Запуск приложения")
    try:
        input_path, output_dir = get_args()
        process_image(input_path, output_dir)
    except FileNotFoundError as e:
        print(f"Ошибка файла: {e}")
        sys.exit(1)
    except ValueError as e:
        print(f"Ошибка значения: {e}")
        sys.exit(1)
    except IOError as e:
        print(f"Ошибка ввода-вывода: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nПроцесс прерван пользователем.")
        sys.exit(0)
    except Exception as e:
        print(f"Неожиданная ошибка: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import argparse


def load_image(file_path: str) -> np.ndarray:
    """
    Загружает изображение из файла и возвращает его как numpy массив.

    Args:
        file_path (str): Путь к файлу изображения.

    Returns:
        np.ndarray: Изображение в виде массива.

    Raises:
        FileNotFoundError: Если файл не найден.
        ValueError: Если файл не является изображением.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Файл {file_path} не найден.")

    try:
        image = Image.open(file_path)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        return np.array(image)
    except Exception as e:
        raise ValueError(f"Не удалось загрузить изображение: {e}")


def get_image_size(image: np.ndarray) -> tuple[int, int, int]:
    """
    Возвращает размеры изображения (высота, ширина, количество каналов).

    Args:
        image (np.ndarray): Изображение в виде массива.

    Returns:
        tuple[int, int, int]: Размеры изображения.
    """
    return image.shape[0], image.shape[1], image.shape[2]


def add_white_noise(image: np.ndarray, noise_level: float = 0.1) -> np.ndarray:
    """
    Накладывает белый шум на изображение.

    Args:
        image (np.ndarray): Исходное изображение.
        noise_level (float): Уровень шума (от 0 до 1). По умолчанию 0.1.

    Returns:
        np.ndarray: Изображение с шумом.
    """
    noise = np.random.normal(0, noise_level * 255, image.shape).astype(np.int16)
    noisy_image = image.astype(np.int16) + noise
    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)
    return noisy_image


def display_images(original: np.ndarray, processed: np.ndarray, title: str = "Сравнение"):
    """
    Отображает исходное и обработанное изображения рядом.

    Args:
        original (np.ndarray): Исходное изображение.
        processed (np.ndarray): Обработанное изображение.
        title (str): Заголовок окна.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(original)
    axes[0].set_title("Оригинал")
    axes[0].axis('off')

    axes[1].imshow(processed)
    axes[1].set_title("С белым шумом")
    axes[1].axis('off')

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def save_image(image: np.ndarray, output_path: str):
    """
    Сохраняет изображение в файл.

    Args:
        image (np.ndarray): Изображение для сохранения.
        output_path (str): Путь для сохранения.

    Raises:
        IOError: Если не удалось сохранить файл.
    """
    try:
        img = Image.fromarray(image)
        img.save(output_path)
        print(f"Изображение успешно сохранено: {output_path}")
    except Exception as e:
        raise IOError(f"Ошибка при сохранении файла: {e}")


def main():
    """
    Главная функция программы.
    Парсит аргументы командной строки, загружает изображение,
    накладывает шум, выводит информацию и сохраняет результат.
    """
    parser = argparse.ArgumentParser(description="Лабораторная работа: наложение белого шума на изображение.")
    parser.add_argument("input_file", type=str, help="Путь к входному изображению")
    parser.add_argument("output_file", type=str, help="Путь для сохранения результата")
    parser.add_argument("--noise-level", type=float, default=0.1,
                        help="Уровень шума (по умолчанию 0.1)")

    args = parser.parse_args()

    try:
        image = load_image(args.input_file)

        height, width, channels = get_image_size(image)
        print(f"Размер изображения: {width}x{height}, каналов: {channels}")

        noisy_image = add_white_noise(image, args.noise_level)

        display_images(image, noisy_image, f"Шум: {args.noise_level}")

        save_image(noisy_image, args.output_file)

    except Exception as e:
        print(f"Ошибка: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
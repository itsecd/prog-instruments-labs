import argparse
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np


CHANNEL_ORDER = {
    "RGB": (2, 1, 0),
    "RBG": (2, 0, 1),
    "GRB": (1, 2, 0),
    "GBR": (1, 0, 2),
    "BRG": (0, 2, 1),
    "BGR": (0, 1, 2),
}


def load_image(image_path: str) -> np.ndarray:
    """Загрузка изображения"""
    try:
        image = cv2.imread(image_path)
        if image is None:
            print(f"Ошибка: не удалось загрузить изображение '{image_path}'")
            return None
        print(f"Изображение загружено: {image_path}")
        return image
    except Exception as e:
        print(f"Ошибка при загрузке изображения: {e}")
        return None


def get_dimensions(image: np.ndarray) -> tuple[int, int, int]:
    """Получение размеров изображения"""
    height, width = image.shape[:2]
    channels = image.shape[2] if image.ndim == 3 else 1
    return height, width, channels


def print_dimensions(image: np.ndarray) -> None:
    height, width, channels = get_dimensions(image)
    suffix = " (grayscale)" if image.ndim == 2 else ""
    print(f"Размер изображения: {width}x{height}, каналы: {channels}{suffix}")


def is_color_image(image: np.ndarray) -> bool:
    return image.ndim == 3 and image.shape[2] == 3


def swap_channels(image: np.ndarray, swap_mode: str = "RGB") -> np.ndarray:
    """Перестановка цветовых каналов изображения"""
    if not is_color_image(image):
        print("Изображение не имеет 3 цветовых канала. Возвращаем исходное.")
        return image.copy()

    if swap_mode not in CHANNEL_ORDER:
        print(f"Неизвестный режим '{swap_mode}'. Используется режим RGB.")
        swap_mode = "RGB"

    indices = CHANNEL_ORDER[swap_mode]
    swapped = image[:, :, indices]

    print(f"Каналы изменены: BGR -> {swap_mode}")
    return swapped


def to_rgb(image: np.ndarray) -> np.ndarray:
    if is_color_image(image):
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def display_result(
    original: np.ndarray, result: np.ndarray, swap_mode: str
) -> None:
    """Отображение результата обработки"""
    _, axes = plt.subplots(1, 2, figsize=(14, 6))

    images = (original, result)
    titles = (
        "Исходное изображение",
        f"После замены каналов ({swap_mode})",
    )

    for axis, image, title in zip(axes, images, titles):
        axis.imshow(to_rgb(image))
        axis.set_title(title)
        axis.axis("off")

    plt.suptitle("Сравнение до и после замены цветовых каналов", fontsize=14)
    plt.tight_layout()
    plt.show()


def save_image(output_path: str, image: np.ndarray, swap_mode: str) -> None:
    """Сохранение изображения"""
    try:
        if not output_path.lower().endswith((".jpg", ".jpeg", ".png")):
            output_path += ".jpg"
            print(f"Добавлено расширение .jpg: {output_path}")

        if swap_mode != "BGR":
            save_img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            save_img = image

        cv2.imwrite(output_path, save_img)
        print(f"Изображение сохранено: {output_path}")

    except Exception as e:
        print(f"Ошибка при сохранении изображения: {e}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Программа для замены цветовых каналов изображения"
    )
    parser.add_argument(
        "--input", "-i", required=True, help="Путь к исходному изображению"
    )
    parser.add_argument(
        "--output", "-o", default="result_image.jpg",
        help="Путь для сохранения результата"
    )
    parser.add_argument(
        "--mode", "-m", default="RGB",
        choices=tuple(CHANNEL_ORDER),
        help="Режим замены цветовых каналов"
    )
    return parser.parse_args()


def print_run_info(args: argparse.Namespace) -> None:
    print("\nПерестановка цветовых каналов изображения\n")
    print(f"Исходный файл: {args.input}")
    print(f"Выходной файл: {args.output}")
    print(f"Режим замены: {args.mode}\n")


def main() -> None:
    args = parse_args()

    if not os.path.exists(args.input):
        print(f"Ошибка: файл '{args.input}' не найден")
        sys.exit(1)

    print_run_info(args)
    original_image = load_image(args.input)

    if original_image is None:
        sys.exit(1)

    print_dimensions(original_image)
    print("\nВыполняется замена цветовых каналов")

    result_image = swap_channels(original_image, args.mode)
    save_image(args.output, result_image, args.mode)
    display_result(original_image, result_image, args.mode)

    print("\nВсе работает без ошибок\n")


if __name__ == "__main__":
    main()
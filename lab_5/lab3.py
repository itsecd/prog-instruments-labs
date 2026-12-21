import argparse
import logging
import sys
from pathlib import Path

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

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
LOG_FILE = Path(__file__).with_name("image_processor.log")
LOGGER = logging.getLogger(__name__)


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOG_FILE, encoding="utf-8"),
        ],
    )


def load_image(image_path: Path) -> np.ndarray:
    """Загружает изображение из файла."""
    LOGGER.info("Загрузка изображения: %s", image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Файл '{image_path}' не найден")

    image = cv2.imread(str(image_path))

    if image is None:
        raise OSError(f"Не удалось загрузить изображение '{image_path}'")

    LOGGER.info("Изображение загружено: %s", image_path)
    return image


def get_dimensions(image: np.ndarray) -> tuple[int, int, int]:
    """Возвращает высоту, ширину и число каналов изображения."""
    height, width = image.shape[:2]
    channels = image.shape[2] if image.ndim == 3 else 1
    return height, width, channels


def log_dimensions(image: np.ndarray) -> None:
    """Записывает размеры изображения в журнал."""
    height, width, channels = get_dimensions(image)
    suffix = " (grayscale)" if image.ndim == 2 else ""

    LOGGER.info(
        "Размер изображения: %sx%s, каналов: %s%s",
        width,
        height,
        channels,
        suffix,
    )


def is_color_image(image: np.ndarray) -> bool:
    """Проверяет, является ли изображение цветным с тремя каналами."""
    return image.ndim == 3 and image.shape[2] == 3


def swap_channels(image: np.ndarray, swap_mode: str = "RGB") -> np.ndarray:
    """Переставляет цветовые каналы изображения."""
    if not is_color_image(image):
        LOGGER.warning(
            "Изображение не имеет трёх цветовых каналов; "
            "оно останется без изменений"
        )
        return image.copy()

    if swap_mode not in CHANNEL_ORDER:
        LOGGER.warning(
            "Неизвестный режим '%s'; вместо него используется RGB",
            swap_mode,
        )
        swap_mode = "RGB"

    LOGGER.info("Перестановка цветовых каналов в режиме %s", swap_mode)
    indices = CHANNEL_ORDER[swap_mode]
    return image[:, :, indices]


def to_rgb(image: np.ndarray) -> np.ndarray:
    """Преобразует BGR-изображение в RGB для отображения."""
    if is_color_image(image):
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def display_result(
    original: np.ndarray,
    result: np.ndarray,
    swap_mode: str,
) -> None:
    """Показывает исходное изображение и результат обработки."""
    LOGGER.info("Подготовка изображений для отображения")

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

    LOGGER.info("Отображение изображений завершено")


def prepare_output_path(path: Path) -> Path:
    """Добавляет расширение JPG, если у файла нет поддерживаемого расширения."""
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        new_path = Path(f"{path}.jpg")
        LOGGER.info("К выходному пути добавлено расширение JPG: %s", new_path)
        return new_path

    return path


def save_image(output_path: Path, image: np.ndarray, swap_mode: str) -> None:
    """Сохраняет обработанное изображение."""
    LOGGER.info("Сохранение изображения: %s", output_path)

    if swap_mode != "BGR":
        image_to_save = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        image_to_save = image

    if not cv2.imwrite(str(output_path), image_to_save):
        raise OSError(f"Не удалось сохранить изображение '{output_path}'")

    LOGGER.info("Изображение сохранено: %s", output_path)


def parse_args() -> argparse.Namespace:
    """Читает аргументы командной строки."""
    parser = argparse.ArgumentParser(
        description="Программа для замены цветовых каналов изображения"
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        type=Path,
        help="Путь к исходному изображению",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=Path("result_image.jpg"),
        type=Path,
        help="Путь для сохранения результата",
    )
    parser.add_argument(
        "--mode",
        "-m",
        default="RGB",
        choices=tuple(CHANNEL_ORDER),
        help="Режим замены цветовых каналов",
    )
    return parser.parse_args()


def log_run_info(args: argparse.Namespace) -> None:
    """Записывает параметры запуска программы."""
    LOGGER.info(
        "Запуск обработки: входной файл=%s, выходной файл=%s, режим=%s",
        args.input,
        args.output,
        args.mode,
    )


def main() -> int:
    setup_logging()
    args = parse_args()

    try:
        log_run_info(args)

        original_image = load_image(args.input)
        log_dimensions(original_image)

        result_image = swap_channels(original_image, args.mode)
        output_path = prepare_output_path(args.output)

        save_image(output_path, result_image, args.mode)
        display_result(original_image, result_image, args.mode)

    except (OSError, cv2.error):
        LOGGER.exception("Не удалось обработать изображение")
        return 1

    LOGGER.info("Обработка изображения успешно завершена")
    return 0


if __name__ == "__main__":
    sys.exit(main())
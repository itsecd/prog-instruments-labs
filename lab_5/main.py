"""Добавление гауссовского шума к изображению с журналированием событий."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)


def configure_logging(level: str, log_file: Path | None = None) -> None:
    """Настраивает вывод журнала в stderr и, при необходимости, в файл."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )


def load_image(file_path: str) -> np.ndarray:
    """Загружает изображение и преобразует его в массив RGB."""
    logger.info("Loading image: path=%s", file_path)
    try:
        with Image.open(file_path) as image:
            if image.mode != "RGB":
                logger.debug("Converting image to RGB: original_mode=%s", image.mode)
                image = image.convert("RGB")
            result = np.array(image)
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Не удалось загрузить изображение: {file_path}") from exc
    logger.info(
        "Image loaded: path=%s width=%d height=%d channels=%d",
        file_path, result.shape[1], result.shape[0], result.shape[2],
    )
    return result


def get_image_size(image: np.ndarray) -> tuple[int, int, int]:
    """Возвращает высоту, ширину и число каналов изображения."""
    return image.shape[0], image.shape[1], image.shape[2]


def add_white_noise(image: np.ndarray, noise_level: float = 0.1) -> np.ndarray:
    """Накладывает белый шум на изображение."""
    logger.info("Adding white noise: level=%s", noise_level)
    noise = np.random.normal(0, noise_level * 255, image.shape).astype(np.int16)
    noisy_image = image.astype(np.int16) + noise
    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)
    logger.debug("Noise applied: pixels=%d", image.shape[0] * image.shape[1])
    return noisy_image


def display_images(original: np.ndarray, processed: np.ndarray, title: str = "Сравнение") -> None:
    """Показывает исходное и обработанное изображения рядом."""
    logger.info("Displaying original and processed images")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(original)
    axes[0].set_title("Оригинал")
    axes[0].axis("off")
    axes[1].imshow(processed)
    axes[1].set_title("С белым шумом")
    axes[1].axis("off")
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()
    plt.close(fig)


def save_image(image: np.ndarray, output_path: str) -> None:
    """Сохраняет обработанное изображение."""
    logger.info("Saving processed image: path=%s", output_path)
    Image.fromarray(image).save(output_path)
    logger.info("Processed image saved: path=%s", output_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Добавление белого шума к изображению")
    parser.add_argument("input_file", help="Путь к исходному изображению")
    parser.add_argument("output_file", help="Путь для сохранения результата")
    parser.add_argument("--noise-level", type=float, default=0.1,
                        help="Уровень шума от 0 до 1 (по умолчанию 0.1)")
    parser.add_argument("--no-display", action="store_true", help="Не открывать окно сравнения")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"),
                        default="INFO", help="Минимальный уровень журнала")
    parser.add_argument("--log-file", type=Path, help="Дополнительный файл журнала")
    args = parser.parse_args()

    try:
        configure_logging(args.log_level, args.log_file)
    except OSError as exc:
        print(f"Не удалось открыть файл журнала: {exc}", file=sys.stderr)
        return 1

    logger.info("Image processing started: input=%s output=%s", args.input_file, args.output_file)
    if not 0 <= args.noise_level <= 1:
        logger.error("Invalid noise level: value=%s expected=0..1", args.noise_level)
        return 2
    if args.noise_level == 0:
        logger.warning("Noise level is zero: image pixels will remain unchanged")

    try:
        image = load_image(args.input_file)
        height, width, channels = get_image_size(image)
        print(f"Размер изображения: {width}x{height}, каналов: {channels}")
        noisy_image = add_white_noise(image, args.noise_level)
        if not args.no_display:
            display_images(image, noisy_image, f"Шум: {args.noise_level}")
        save_image(noisy_image, args.output_file)
    except (OSError, ValueError, RuntimeError):
        logger.exception("Image processing failed: input=%s output=%s", args.input_file, args.output_file)
        return 1

    logger.info("Image processing completed: output=%s", args.output_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())

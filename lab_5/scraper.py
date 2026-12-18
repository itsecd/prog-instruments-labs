import csv
import logging
import os
from typing import List, Optional, Tuple

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


def create_directory(path: str) -> None:
    """
    Создает директорию, если она не существует.
    """
    if not os.path.exists(path):
        try:
            os.makedirs(path)
            logger.info("Создана директория для сохранения файлов: '%s'", path)
        except OSError:
            logger.exception("Ошибка при создании директории '%s'", path)
    else:
        logger.debug("Директория '%s' уже существует", path)


def save_annotation(data: List[Tuple[str, str]], filepath: str) -> None:
    """
    Сохраняет список путей в CSV файл.
    """
    header = ["Absolute Path", "Relative Path"]
    try:
        with open(filepath, mode="w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(data)
        logger.info(
            "Аннотация успешно сохранена в '%s' (записей: %d)",
            filepath,
            len(data),
        )
    except OSError:
        logger.exception("Ошибка при записи файла аннотации '%s'", filepath)


def download_file(url: str, save_folder: str, filename: str) -> Optional[str]:
    """
    Скачивает файл по URL.
    """
    logger.debug("Начало скачивания '%s' из %s", filename, url)
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()

        path = os.path.join(save_folder, filename)
        with open(path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

        file_size_kb = os.path.getsize(path) / 1024
        logger.debug(
            "Файл '%s' успешно сохранён (%.1f КБ) по пути '%s'",
            filename,
            file_size_kb,
            path,
        )
        return path
    except requests.exceptions.RequestException as e:
        logger.error("Ошибка сети при скачивании '%s' (%s): %s", filename, url, e)
    except OSError:
        logger.exception("Ошибка записи файла '%s' в папку '%s'", filename, save_folder)
    return None


def scrape_mixkit_audio(
    limit: int,
    save_dir: str,
) -> List[Tuple[str, str]]:
    """
    Основная функция парсинга аудио.
    """
    base_url = "https://mixkit.co/free-stock-music/instrument/piano/"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/91.0.4472.124 Safari/537.36"
        )
    }

    create_directory(save_dir)
    downloaded_files: List[Tuple[str, str]] = []
    count = 0
    page = 1

    logger.info("Запуск загрузки до %d аудиофайлов в директорию '%s'", limit, save_dir)

    while count < limit:
        current_url = f"{base_url}?page={page}"
        logger.info("Обработка страницы %d (%s)", page, current_url)

        try:
            response = requests.get(current_url, headers=headers, timeout=10)
            if response.status_code != 200:
                logger.warning(
                    "Страница %d недоступна: получен HTTP-статус %d. Парсинг остановлен.",
                    page,
                    response.status_code,
                )
                break

            if page > 1 and response.url == base_url:
                logger.warning(
                    "Страница %d привела к перенаправлению на базовый URL (%s). Достигнут конец каталога.",
                    page,
                    base_url,
                )
                break

            soup = BeautifulSoup(response.text, "html.parser")
            items = soup.find_all(attrs={"data-test-id": "audio-player"})
            logger.debug("На странице %d найдено аудиоэлементов: %d", page, len(items))

            if not items:
                logger.warning(
                    "На странице %d не найдено аудиоэлементов. Парсинг остановлен.",
                    page,
                )
                break

            for item in items:
                if count >= limit:
                    break

                audio_url = item.get("data-audio-player-preview-url-value")
                if not audio_url:
                    logger.warning(
                        "На странице %d пропущен элемент без ссылки на аудио",
                        page,
                    )
                    continue

                logger.debug("Извлечена ссылка на аудио: %s", audio_url)
                filename = f"track_{count + 1}.mp3"
                full_path = download_file(audio_url, save_dir, filename)

                if full_path:
                    abs_path = os.path.abspath(full_path)
                    rel_path = os.path.relpath(full_path, start=os.getcwd())
                    downloaded_files.append((abs_path, rel_path))
                    count += 1
                    logger.info("[%d/%d] Скачан файл: %s", count, limit, filename)
                else:
                    logger.warning("Не удалось скачать '%s', переход к следующему треку", filename)

            page += 1

        except Exception:
            logger.critical(
                "Критическая ошибка при парсинге страницы %d (%s)",
                page,
                current_url,
                exc_info=True,
            )
            break

    logger.info("Загрузка завершена: скачано %d из %d запрошенных файлов", count, limit)
    return downloaded_files

"""Module for downloading audio files and creating CSV annotations."""

import csv
import logging
import os
from typing import List

import requests
from requests.exceptions import RequestException

logger = logging.getLogger(__name__)


def download_files(links: List[str], save_path: str) -> List[str]:
    """Download audio files from provided links."""
    os.makedirs(save_path, exist_ok=True)
    downloaded: List[str] = []

    for i, link in enumerate(links):
        filename = os.path.join(save_path, f"audio_{i + 1}.mp3")

        try:
            response = requests.get(link, stream=True, timeout=10)
            response.raise_for_status()

            with open(filename, "wb") as file:
                for chunk in response.iter_content(1024):
                    file.write(chunk)

            downloaded.append(filename)
            logger.debug("Сохранён файл %s", filename)
        except (RequestException, OSError) as error:
            logger.error("Ошибка загрузки файла %d (%s)", i + 1, type(error).__name__)

    return downloaded


def create_csv(file_paths: List[str], csv_path: str) -> bool:
    """Create CSV annotation file with absolute and relative paths."""
    try:
        with open(csv_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["absolute_path", "relative_path"])

            for path in file_paths:
                writer.writerow([os.path.abspath(path), os.path.relpath(path)])
    except OSError:
        logger.exception("Ошибка записи CSV %s", csv_path)
        return False
    logger.info("Записан CSV %s, строк данных: %d", csv_path, len(file_paths))
    return True

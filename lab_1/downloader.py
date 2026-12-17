"""Module for downloading audio files and creating CSV annotations."""

import csv
import os
from pathlib import Path

import requests
from requests.exceptions import RequestException


def download_files(links: list[str], save_path: str) -> list[str]:
    """Download audio files from provided links."""
    Path(save_path).mkdir(parents=True, exist_ok=True)
    downloaded: list[str] = []

    for i, link in enumerate(links):
        filename = Path(save_path) / f"audio_{i + 1}.mp3"

        try:
            response = requests.get(link, stream=True, timeout=10)
            response.raise_for_status()

            with filename.open("wb") as file:
                for chunk in response.iter_content(1024):
                    file.write(chunk)

            downloaded.append(str(filename))
        except (RequestException, OSError):
            print(f"Ошибка скачивания: {link}")

    return downloaded


def create_csv(file_paths: list[str], csv_path: str) -> None:
    """Create CSV annotation file with absolute and relative paths."""
    try:
        with Path(csv_path).open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["absolute_path", "relative_path"])

            for path in file_paths:
                writer.writerow([Path(path).absolute(), os.path.relpath(path)])
    except OSError:
        print("Ошибка при создании CSV файла.")

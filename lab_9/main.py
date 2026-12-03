"""
Скачивает .mp3 с Mixkit по заданному запросу и создаёт CSV-аннотацию
с абсолютными и относительными путями к сохранённым файлам.
"""

import argparse
import csv
import logging.config
import sys
from pathlib import Path

import requests
from bs4 import BeautifulSoup
import logging
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

def load_config(env):
    directory = Path(__file__).resolve().parent / 'configs'
    base = OmegaConf.load(directory / 'base.yaml')
    profile = OmegaConf.load(directory / f'{env}.yaml')
    return OmegaConf.merge(base, profile)

class FileIterator:
    """Итерируемый класс: CSV или директория с .mp3."""
    def __init__(self, source: Path) -> None:
      
        if not isinstance(source, Path):
            raise TypeError("Source must be path")
      
        self.source = source
        self.file_paths: list[Path] = []
        self._index = 0

        if self.source.is_file() and self.source.suffix == ".csv":
            self._load_from_csv()
        elif self.source.is_dir():
            self._load_from_dir()
        else:
            raise ValueError(f"Source must be dir or csv file {self.source}")

    def _load_from_csv(self) -> None:
        with self.source.open('r', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            if 'absolute_path' in reader:
                self.file_paths.append(Path(row['absolute path']))
            elif 'relative_path' in reader:
                self.file_paths.append(Path(row['relative path']))
            elif 'filename' in reader:
                self.file_paths.append(Path(row['filename']))
        print(f"Loaded {len(self.file_paths)} path's from CSV file")

    def _load_from_dir(self) -> None:
        """Ищет .mp3 в папке."""
        for p in self.source.rglob("*.mp3"):
            if p.is_file():
                self.file_paths.append(p)

    def __iter__(self) -> "FileIterator":
        self._index = 0
        return self

    def __next__(self) -> Path:
        if self._index >= len(self.file_paths):
            raise StopIteration
        res = self.file_paths[self._index]
        self._index += 1
        return res



def parse_args():
    parser = argparse.ArgumentParser(description='Загрузка MP3 с Mixkit')
    parser.add_argument('search_sound', nargs='?', help='категория звука, например rain')
    parser.add_argument('--env', choices=['dev', 'prod'], default='dev')
    parser.add_argument('-o', '--out', dest='out_dir', help='папка для MP3')
    parser.add_argument('-c', '--csv', dest='csv_file', help='путь к CSV')
    parser.add_argument('--show-config', action='store_true', help='показать настройки и выйти')
    args = parser.parse_args()
    if not args.show_config and not args.search_sound:
        parser.error('для загрузки укажите поисковое слово')
    return args


def build_url(search_sound: str) -> str:
    """Формирует URL для поиска звуков на сайте Mixkit."""
    return f"https://mixkit.co/free-sound-effects/{search_sound}/"


def fetch_html(url: str) -> BeautifulSoup:
    """Скачивает страницу и возвращает BeautifulSoup."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/58.0.3029.110 Safari/537.36"
        )
    }
    resp = requests.get(url, headers=headers)
    return BeautifulSoup(resp.text, "lxml")


def extract_audio_urls(soup: BeautifulSoup, selector: str) -> list[str]:
    """Извлекает из HTML ссылки на MP3."""
    urls = []
    for div in soup.find_all("div", attrs={selector: True}):
        link = div.get(selector)
        if link:
            urls.append(link)
    return urls


def write_csv_annotation(
    files: list[Path], csv_path: Path, base_dir: Path
) -> None:
    """
    Создаёт CSV с колонками filename, absolute_path, relative_path.
    """
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "absolute_path", "relative_path"])
        base = base_dir.resolve()
        for p in files:
            abs_p = p.resolve()
            try:
                rel_p = abs_p.relative_to(base)
            except ValueError:
                rel_p = Path(p.name)
            writer.writerow([p.name, str(abs_p), str(rel_p)])

        logger.info(f"Создан CSV файл: {csv_path}")


def download_mp3(url: str, selector: str, out_dir: Path) -> list[Path]:
    """
    Cкачивает mp3 и возвращает список файлов.
    """
    soup = fetch_html(url)
    urls = extract_audio_urls(soup, selector)

    logger.info(f"Найдено {len(urls)} ссылок")

    if not urls:
        logger.warning("Не найдено MP3 на сайте")
        return []
    
    out_dir.mkdir(exist_ok=True)
    files = []
    for audio_url in urls:
        filename = Path(audio_url).name
        audio_file = out_dir / filename
        with requests.get(audio_url, stream=True) as resp:
            resp.raise_for_status()
            with audio_file.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=64 * 1024):
                    f.write(chunk)
        files.append(audio_file)
        logger.debug(f"Скачан файл: {audio_file}")
    return files

def main() -> None:
    setup_logging()
    args = parse_args()
    logger.info(f"Ищу музыку: {args.search_sound}")
    out_dir = Path(args.out_dir)
    csv_path = Path(args.csv_file)
    url = build_url(args.search_sound)

    try:
        files = download_mp3(url, "data-audio-player-preview-url-value", out_dir)

        if not files:
            return 

        iterator = FileIterator(out_dir)
        write_csv_annotation(list(iterator), csv_path, out_dir)
    except Exception:
        logger.exception("Не удалось скачать звук или создать CSV")
        


if __name__ == "__main__":
    main()


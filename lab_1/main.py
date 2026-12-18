import argparse
import sys

from iterator import FilePathIterator
from scraper import save_annotation, scrape_mixkit_audio


def main() -> None:
    """Главная функция."""
    parser = argparse.ArgumentParser(
        description="Программа для скачивания музыки с Mixkit"
    )
    parser.add_argument(
        "-l",
        "--limit",
        type=int,
        default=5,
        help="Количество файлов (50-1000)",
    )
    parser.add_argument(
        "-d",
        "--dataset_dir",
        type=str,
        default="dataset",
        help="Папка для сохранения файлов",
    )
    parser.add_argument(
        "-a",
        "--annotation_file",
        type=str,
        default="annotation.csv",
        help="Имя файла аннотации",
    )

    args = parser.parse_args()
    limit: int = args.limit
    dataset_dir: str = args.dataset_dir
    annotation_file: str = args.annotation_file

    print("Скачивание файлов")
    files_data = scrape_mixkit_audio(limit=limit, save_dir=dataset_dir)

    if not files_data:
        print("Файлы не были скачаны. Завершение работы.")
        sys.exit(1)

    print("\nСоздание аннотации")
    save_annotation(files_data, annotation_file)

    print("\nТестирование итератора")
    try:
        file_iter = FilePathIterator(annotation_file)
        print(f"Итератор создан для файла: {annotation_file}")

        for i, path in enumerate(file_iter):
            print(f"Файл {i + 1}: {path}")
            if i >= 2:
                print("(остальные файлы скрыты)")
                break
    except OSError as e:
        print(f"Ошибка при работе с итератором: {e}")


if __name__ == "__main__":
    main()

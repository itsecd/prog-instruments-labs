import argparse
import logging
import sys

from iterator import FilePathIterator
from logger_config import setup_logging
from scraper import save_annotation, scrape_mixkit_audio

logger = logging.getLogger(__name__)


def main() -> None:
    """
    Главная функция.
    """
    parser = argparse.ArgumentParser(description="Программа для скачивания музыки с Mixkit")
    parser.add_argument(
        "-l", "--limit", type=int, default=5, help="Количество файлов (50-1000)"
    )
    parser.add_argument(
        "-d", "--dataset_dir", type=str, default="dataset", help="Папка для сохранения файлов"
    )
    parser.add_argument(
        "-a", "--annotation_file", type=str, default="annotation.csv", help="Имя файла аннотации"
    )
    parser.add_argument(
        "--log-file", type=str, default="app.log", help="Путь к файлу логов"
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Уровень логирования в консоль",
    )

    args = parser.parse_args()

    setup_logging(
        log_file=args.log_file,
        console_level=getattr(logging, args.log_level),
    )

    logger.info(
        "Запуск приложения (limit=%d, dataset_dir='%s', annotation_file='%s', log_level=%s)",
        args.limit,
        args.dataset_dir,
        args.annotation_file,
        args.log_level,
    )

    logger.info("Этап 1: Скачивание файлов")
    files_data = scrape_mixkit_audio(
        limit=args.limit,
        save_dir=args.dataset_dir,
    )

    if not files_data:
        logger.error("Ни один файл не был скачан. Аварийное завершение работы.")
        sys.exit(1)

    logger.info("Этап 2: Создание файла аннотации")
    save_annotation(files_data, args.annotation_file)

    logger.info("Этап 3: Тестирование итератора")
    try:
        file_iter = FilePathIterator(args.annotation_file)
        logger.info("Итератор создан для файла '%s'", args.annotation_file)

        for i, path in enumerate(file_iter):
            logger.info("Файл %d: %s", i + 1, path)
            if i >= 2:
                logger.info("Остальные файлы скрыты при тестовом выводе")
                break

    except Exception:
        logger.exception("Ошибка при работе с итератором")

    logger.info("Работа приложения успешно завершена")


if __name__ == "__main__":
    main()

import argparse
import logging
import sys
from pathlib import Path

if __package__:
    from .io_utils import check_paths, read_file, write_file
    from .log_utils import setup_logger
    from .processing import filter_forms, split_forms
else:
    from io_utils import check_paths, read_file, write_file
    from log_utils import setup_logger
    from processing import filter_forms, split_forms


def parse_args() -> argparse.Namespace:
    """Парсинг аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Отбор анкет с женскими именами на букву А."
    )
    parser.add_argument(
        "input_file",
        type=Path,
        help="Путь к входному файлу с анкетами",
    )
    parser.add_argument(
        "output_file",
        type=Path,
        help="Путь для сохранения результата",
    )

    return parser.parse_args()


def process_file(input_file: str | Path, output_file: str | Path) -> int:
    """Обработка файла и подсчет количества подходящих анкет."""
    logger = logging.getLogger("forms")
    logger.debug("Проверка путей к файлам")
    check_paths(input_file, output_file)

    logger.debug("Чтение файла %s", Path(input_file).name)
    content = read_file(input_file)
    logger.info("Прочитано символов: %d", len(content))

    forms = split_forms(content)
    logger.debug("Количество анкет: %d", len(forms))

    valid_forms = filter_forms(forms)
    logger.info("Отобрано %d из %d", len(valid_forms), len(forms))

    if not valid_forms:
        logger.warning("Подходящих анкет нет")

    logger.debug("Запись в файл %s", Path(output_file).name)
    write_file(output_file, valid_forms)
    logger.info("Записано анкет: %d", len(valid_forms))
    return len(valid_forms)


def main() -> None:
    """Основная логика программы."""
    args = parse_args()

    try:
        logger = setup_logger(Path(__file__).parent / "logs")
    except OSError as e:
        print("Ошибка при создании папки для логов:", e, file=sys.stderr)
        sys.exit(1)

    try:
        logger.info("Начало обработки анкет")
        count = process_file(args.input_file, args.output_file)
        print("Количество подходящих анкет:", count)
        logger.info("Обработка завершена")
    except (OSError, ValueError):
        logger.exception("Ошибка обработки файла")
        sys.exit(1)


if __name__ == "__main__":
    main()

import csv
import logging
from typing import Iterator, List

logger = logging.getLogger(__name__)


class FilePathIterator:
    """
    Итератор для перебора путей к файлам из CSV-аннотации.
    """

    def __init__(self, annotation_file: str) -> None:
        """
        Инициализирует итератор.
        """
        logger.debug("Инициализация FilePathIterator для файла '%s'", annotation_file)
        self.data: List[str] = []
        self.index: int = 0
        self._load_data(annotation_file)
        self.limit: int = len(self.data)

    def _load_data(self, filepath: str) -> None:
        """
        Загружает данные из CSV файла в память.
        """
        try:
            with open(filepath, mode="r", encoding="utf-8") as file:
                reader = csv.reader(file)
                header = next(reader, None)
                logger.debug("Прочитан заголовок CSV: %s", header)
                for row in reader:
                    if row:
                        self.data.append(row[0])

            if self.data:
                logger.info(
                    "Из файла аннотации '%s' загружено записей: %d",
                    filepath,
                    len(self.data),
                )
            else:
                logger.warning("Файл аннотации '%s' не содержит записей", filepath)
        except FileNotFoundError:
            logger.error("Файл аннотации '%s' не найден", filepath)
            self.data = []
        except Exception:
            logger.exception("Ошибка при чтении файла аннотации '%s'", filepath)
            self.data = []

    def __iter__(self) -> Iterator[str]:
        """Возвращает экземпляр итератора."""
        return self

    def __next__(self) -> str:
        """
        Возвращает следующий путь из списка.
        """
        if self.index < self.limit:
            path = self.data[self.index]
            self.index += 1
            logger.debug("Возвращён элемент [%d/%d]: %s", self.index, self.limit, path)
            return path
        else:
            logger.debug("Итерация завершена (обработано элементов: %d)", self.limit)
            raise StopIteration

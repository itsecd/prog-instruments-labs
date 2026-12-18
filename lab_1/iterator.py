import csv
from collections.abc import Iterator


class FilePathIterator:
    """Итератор для перебора путей к файлам из CSV-аннотации."""

    def __init__(self, annotation_file: str) -> None:
        """Инициализирует итератор."""
        self.data: list[str] = []
        self.index: int = 0
        self._load_data(annotation_file)
        self.limit: int = len(self.data)

    def _load_data(self, filepath: str) -> None:
        """Загружает данные из CSV-файла в память."""
        try:
            with open(filepath, encoding="utf-8") as file:
                reader = csv.reader(file)
                next(reader, None)
                for row in reader:
                    if row:
                        self.data.append(row[0])
        except FileNotFoundError:
            print(f"Ошибка: файл аннотации '{filepath}' не найден.")
            self.data = []
        except (OSError, csv.Error) as e:
            print(f"Ошибка чтения аннотации: {e}")
            self.data = []

    def __iter__(self) -> Iterator[str]:
        """Возвращает экземпляр итератора."""
        return self

    def __next__(self) -> str:
        """Возвращает следующий путь из списка."""
        if self.index < self.limit:
            path = self.data[self.index]
            self.index += 1
            return path
        raise StopIteration

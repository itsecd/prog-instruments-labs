"""Чтение и запись двоичных файлов."""


def read_bytes(path: str) -> bytes:
    """Читает файл целиком без преобразования данных."""
    with open(path, "rb") as source:
        return source.read()


def write_bytes(path: str, data: bytes) -> None:
    """Записывает данные с заменой прежнего содержимого."""
    with open(path, "wb") as target:
        target.write(data)

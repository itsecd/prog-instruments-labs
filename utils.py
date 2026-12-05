def read_file(filename: str) -> str:
    """Читает и возвращает содержимое текстового файла как есть."""
    with open(filename, "r", encoding="utf-8") as file:
        return file.read()


def write_file(filename: str, content: str) -> None:
    """Записывает текстовое содержимое в файл."""
    with open(filename, "w", encoding="utf-8") as file:
        file.write(content)

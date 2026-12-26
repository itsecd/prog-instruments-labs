from pathlib import Path


def read_file(file_path: str | Path) -> str:
    """Чтение файла с анкетами."""
    path = Path(file_path)
    with path.open("r", encoding="utf-8-sig") as file:
        return file.read()


def write_file(file_path: str | Path, data: list[str]) -> None:
    """Сохранение списка анкет в текстовый файл."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        file.write("\n\n".join(data))


def check_paths(input_file: str | Path, output_file: str | Path) -> None:
    """Проверяет, что результат не записывается в исходный файл."""
    input_path = Path(input_file)
    output_path = Path(output_file)

    if input_path.resolve() == output_path.resolve():
        raise ValueError("Входной и выходной файлы должны различаться")

    if output_path.exists() and input_path.samefile(output_path):
        raise ValueError("Входной и выходной файлы должны различаться")

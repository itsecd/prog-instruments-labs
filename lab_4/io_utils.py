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

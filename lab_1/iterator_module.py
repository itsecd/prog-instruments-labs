"""Iterate over audio paths in a directory or CSV annotation."""

import csv
from collections.abc import Iterator
from pathlib import Path
from typing import Self


class AudioIterator(Iterator[str]):
    def __init__(self, source: str) -> None:
        path = Path(source)
        if path.is_file():
            try:
                with path.open(encoding="utf-8", newline="") as stream:
                    rows = csv.reader(stream)
                    next(rows, None)
                    paths = [row[0] for row in rows if row]
            except OSError as error:
                raise ValueError("Не удалось открыть CSV файл") from error
        elif path.is_dir():
            paths = [str(p) for p in path.iterdir() if p.is_file() and p.suffix == ".mp3"]
        else:
            raise ValueError("Неверный источник данных")
        self.paths = iter(paths)

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> str:
        return next(self.paths)

"""Расчёт амплитуд и обработка таблицы аудиозаписей."""

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

RELATIVE_PATH = "Относительный путь"
ABSOLUTE_PATH = "Абсолютный путь"
AMPLITUDE = "Средняя амплитуда"
AMPLITUDE_RANGE = "Диапазон амплитуды"
BIN_SIZE = 0.01


def mean_amplitude(samples: np.ndarray) -> float:
    """Усредняет каналы каждого кадра, затем берёт среднее по модулю."""
    if samples.size == 0:
        raise ValueError("Аудиозапись не содержит отсчётов")
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    return float(np.mean(np.abs(samples)))


def read_audio_mean_amplitude(filepath: str | Path) -> float:
    """Читает аудиофайл и указывает его имя при ошибке декодирования."""
    try:
        samples, _ = sf.read(filepath)
        return mean_amplitude(samples)
    except (sf.SoundFileError, ValueError) as error:
        raise ValueError(f"Не удалось обработать {filepath} — {error}") from error


def assign_range(value: float, bin_size: float = BIN_SIZE) -> str:
    """Возвращает границы диапазона в формате исходной таблицы."""
    if bin_size <= 0:
        raise ValueError("Шаг диапазона должен быть положительным")
    start = (value // bin_size) * bin_size
    return f"{start:.3f}–{start + bin_size:.3f}"


def resolve_audio_path(directory: Path, relative: str, absolute: str) -> Path:
    """При переносе набора данных ищет запись относительно файла аннотации."""
    path = Path(absolute)
    if path.is_absolute() and path.is_file():
        return path
    local_path = directory / relative.replace("\\", "/")
    if local_path.is_file():
        return local_path
    raise FileNotFoundError(f"Аудиофайл не найден — {relative or absolute}")


def read_annotation(csv_path: Path) -> pd.DataFrame:
    """Проверяет структуру CSV и оставляет только столбцы с путями."""
    data = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    columns = [RELATIVE_PATH, ABSOLUTE_PATH]
    missing = [name for name in columns if name not in data.columns]
    if missing:
        raise ValueError(f"В аннотации отсутствуют столбцы — {', '.join(missing)}")
    if data.empty:
        raise ValueError("В аннотации нет аудиозаписей")
    return data[columns].copy()


def build_dataframe(csv_path: str | Path) -> pd.DataFrame:
    """Дополняет пути из аннотации амплитудами и их диапазонами."""
    path = Path(csv_path)
    data = read_annotation(path)
    data[AMPLITUDE] = [
        read_audio_mean_amplitude(resolve_audio_path(path.parent, relative, absolute))
        for relative, absolute in data.itertuples(index=False, name=None)
    ]
    data[AMPLITUDE_RANGE] = data[AMPLITUDE].map(assign_range)
    return data


def prepare_tables(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Сортирует записи и выбирает весь диапазон с минимальной амплитудой."""
    ordered = data.sort_values(by=AMPLITUDE, ignore_index=True)
    first_range = ordered.at[0, AMPLITUDE_RANGE]
    selected = ordered[ordered[AMPLITUDE_RANGE] == first_range].reset_index(drop=True)
    return ordered, selected

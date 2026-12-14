import wave
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AMP_BINS: tuple[float, ...] = (0.0, 0.1, 0.2, 0.4, 0.6, 1.0)
AMP_LABELS: tuple[str, ...] = ("0-0.1", "0.1-0.2", "0.2-0.4", "0.4-0.6", "0.6-1.0")
INT16_MAX_AMP: float = 32768.0


def dataframe_read(csv_path: str | Path) -> pd.DataFrame:
    """
    Загружает датафрейм из CSV и берёт две последние колонки (пути)
    """
    try:
        df = pd.read_csv(csv_path)
        return df.iloc[:, -2:].copy()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Файл {csv_path} не найден") from exc
    except Exception as exc:
        raise RuntimeError(f"Произошла ошибка при чтении {csv_path}: {exc}") from exc


def calc_max_amp(filename: str | Path) -> float:
    """Только для WAV файлов (16-битный PCM)"""
    with wave.open(str(filename), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        samples = np.frombuffer(frames, dtype=np.int16)
        max_abs = np.max(np.abs(samples.astype(np.int32)))
        return float(max_abs / INT16_MAX_AMP)


def assign_amp_range(value: float) -> str:
    """
    Присваивает диапазон амплитуды по заданным интервалам
    """
    if value < AMP_BINS[0] or value > AMP_BINS[-1]:
        raise ValueError(f"Амплитуда {value} вне допустимого диапазона [0, 1]")
    for i in range(len(AMP_BINS) - 1):
        if AMP_BINS[i] <= value < AMP_BINS[i + 1]:
            return AMP_LABELS[i]
    return AMP_LABELS[-1]


def create_max_amp(df: pd.DataFrame) -> pd.DataFrame:
    """
    Добавляет колонку максимальной амплитуды и диапазонов (не мутируя исходный df)
    """
    result = df.copy()
    result["max_amp"] = result["absolute_path"].apply(calc_max_amp)
    result["amp_range"] = result["max_amp"].apply(assign_amp_range)
    return result


def sort_by_amp_range(df: pd.DataFrame) -> pd.DataFrame:
    """
    Сортирует датафрейм по диапазону амплитуды
    """
    result = df.copy()
    result["amp_range"] = pd.Categorical(
        result["amp_range"], categories=list(AMP_LABELS), ordered=True
    )
    return result.sort_values("amp_range").reset_index(drop=True)


def filter_by_amp_range(df: pd.DataFrame, amp_range: str) -> pd.DataFrame:
    """
    Фильтрует датафрейм по диапазону амплитуды
    """
    if amp_range not in AMP_LABELS:
        raise ValueError(f"Неизвестный диапазон амплитуды: {amp_range}")
    return df[df["amp_range"] == amp_range].copy()


def save_df(df: pd.DataFrame, output_path: str | Path) -> None:
    """
    Сохраняет датафрейм в CSV
    """
    out_file = Path(f"{output_path}.csv")
    df.to_csv(out_file, index=False)
    print(f"Датафрейм сохранен в {out_file}")


def create_chart(df: pd.DataFrame, output_path: str | Path) -> None:
    """
    Отображает и сохраняет гистограмму распределения амплитудных диапазонов
    """
    counts = df["amp_range"].value_counts().reindex(AMP_LABELS, fill_value=0)

    plt.figure(figsize=(8, 5))
    counts.plot(kind="bar", color="skyblue", edgecolor="black")
    plt.title("Распределение файлов по диапазонам максимальной амплитуды")
    plt.xlabel("Диапазон максимальной амплитуды")
    plt.ylabel("Количество файлов")
    plt.xticks(rotation=45)
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_file = Path(f"{output_path}.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Гистограмма сохранена в {out_file}")

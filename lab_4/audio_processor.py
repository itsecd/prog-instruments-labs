import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import wave


def dataframe_read(csv_path: str) -> pd.DataFrame:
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


def calc_max_amp(filename: str) -> float:
    """Только для WAV файлов"""
    with wave.open(filename, "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        samples = np.frombuffer(frames, dtype=np.int16)
        return np.max(np.abs(samples)) / 32768.0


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
    Добавляет колонку максимальной амплитуды и диапазонов
    """
    df["max_amp"] = df["absolute_path"].apply(calc_max_amp)
    df["amp_range"] = df["max_amp"].apply(assign_amp_range)
    return df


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
    return df[df["amp_range"] == amp_range]


def save_df(df: pd.DataFrame, output_path: str) -> None:
    """
    Сохраняет датафрейм в CSV
    """
    df.to_csv(f"{output_path}.csv", index=False)
    print(f"Датафрейм сохранен в {output_path}.csv")


def create_chart(df: pd.DataFrame, output_path: str) -> None:
    """
    Отображает и сохраняет гистограмму распределения амплитудных диапазонов
    """
    counts = df["amp_range"].value_counts().sort_index()

    plt.figure(figsize=(8, 5))
    counts.plot(kind="bar", color="skyblue", edgecolor="black")
    plt.title("Распределение файлов по диапазонам максимальной амплитуды")
    plt.xlabel("Диапазон максимальной амплитуды")
    plt.ylabel("Количество файлов")
    plt.xticks(rotation=45)
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{output_path}.png", dpi=300)
    print(f"Гистограмма сохранена в {output_path}.png")
    plt.show()
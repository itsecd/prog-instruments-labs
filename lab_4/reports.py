"""Сохранение таблиц и построение графика распределения амплитуд."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

from analysis import AMPLITUDE_RANGE


def save_tables(
    directory: Path,
    data: pd.DataFrame,
    ordered: pd.DataFrame,
    selected: pd.DataFrame,
) -> None:
    """Записывает три таблицы в одном формате без служебного индекса."""
    directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "analysis_dataframe.csv": data,
        "sorted_dataframe.csv": ordered,
        "filtered_dataframe.csv": selected,
    }
    for filename, table in tables.items():
        path = directory / filename
        table.to_csv(path, index=False, encoding="utf-8")
        print(f"Сохранена таблица: {path}")


def plot_histogram(data: pd.DataFrame, output_path: Path, *, show: bool = True) -> None:
    """Сохраняет распределение всех записей и по запросу показывает окно."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts = data[AMPLITUDE_RANGE].value_counts().sort_index()
    figure, axes = plt.subplots(figsize=(12, 6))
    try:
        axes.bar(counts.index, counts.values, color="steelblue")
        axes.set(
            xlabel="Диапазон средней амплитуды",
            ylabel="Количество файлов",
            title="Распределение файлов по средней амплитуде",
        )
        axes.yaxis.set_major_locator(MaxNLocator(integer=True))
        axes.tick_params(axis="x", labelrotation=45)
        figure.tight_layout()
        figure.savefig(output_path)
        print(f"Сохранён график: {output_path}")
        if show:
            plt.show()
    finally:
        plt.close(figure)

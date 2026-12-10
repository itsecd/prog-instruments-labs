import sys
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


ORIENTATION_COLORS = {
    'горизонтальное': 'skyblue',
    'квадратное': 'lightgreen',
    'вертикальное': 'lightcoral',
}
ORIENTATION_ORDER = {
    orientation: index for index, orientation in enumerate(ORIENTATION_COLORS)
}
ANNOTATION_FILE = 'annotation.csv'
HISTOGRAM_FILE = 'orientation_histogram.png'
RESULT_FILE = 'lab4_results.csv'


def read_annotation(file_path: str) -> pd.DataFrame:
    """Читает файл аннотации из CSV файла с разделителем ';'."""
    try:
        return pd.read_csv(
            file_path, sep=';', header=None,
            names=['absolute_path', 'relative_path'],
        )
    except FileNotFoundError:
        print(f"Ошибка: файл {file_path} не найден", file=sys.stderr)
        sys.exit(1)


def determine_orientation(image_path: str) -> Optional[str]:
    """Определяет ориентацию изображения по пути."""
    try:
        with Image.open(image_path) as img:
            width, height = img.size
        if width == height:
            return 'квадратное'
        if width > height:
            return 'горизонтальное'
        return 'вертикальное'
    except Exception:
        return None


def add_orientation_column(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет колонку с ориентацией изображений в DataFrame."""
    df_copy = df.copy()
    df_copy['orientation'] = df_copy['absolute_path'].apply(determine_orientation)
    df_copy = df_copy.dropna(subset=['orientation'])
    return df_copy


def sort_by_orientation(df: pd.DataFrame, ascending: bool = True) -> pd.DataFrame:
    """Сортирует DataFrame по ориентации изображений."""
    return df.sort_values(
        'orientation',
        key=lambda column: column.map(ORIENTATION_ORDER),
        ascending=ascending,
    )


def filter_by_orientation(df: pd.DataFrame, orientation: str) -> pd.DataFrame:
    """Фильтрует DataFrame по заданной ориентации."""
    return df[df['orientation'] == orientation].copy()


def create_histogram(
    df: pd.DataFrame, save_path: str = HISTOGRAM_FILE
) -> None:
    """Создает гистограмму распределения ориентаций изображений."""
    orientation_counts = df['orientation'].value_counts()
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        orientation_counts.index,
        orientation_counts.values,
        color=[ORIENTATION_COLORS.get(ori, 'gray')
               for ori in orientation_counts.index],
        edgecolor='black',
    )

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, height, f'{int(height)}',
            ha='center', va='bottom', fontweight='bold',
        )

    ax.set_title('Распределение ориентаций изображений')
    ax.set_xlabel('Ориентация')
    ax.set_ylabel('Количество изображений')
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def save_results(df: pd.DataFrame, file_path: str) -> None:
    """Сохраняет DataFrame с результатами в CSV файл."""
    df.to_csv(file_path, sep=';', index=False, encoding='utf-8')


def display_statistics(df: pd.DataFrame) -> None:
    """Выводит статистику по данным."""
    print(f"Всего изображений: {len(df)}")

    orientation_counts = df['orientation'].value_counts()
    print("\nРаспределение ориентаций:")
    for orientation, count in orientation_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  {orientation}: {count} ({percentage:.1f}%)")


def process_images(file_path: str) -> pd.DataFrame:
    df = read_annotation(file_path)
    print(f"Загружено {len(df)} записей из файла аннотации")

    df = add_orientation_column(df)
    print(f"Обработано {len(df)} изображений")
    display_statistics(df)

    sorted_df = sort_by_orientation(df)
    print("\nДанные отсортированы по ориентации")
    return sorted_df


def main() -> None:
    """Основная функция для выполнения лабораторной работы."""
    print("Лабораторная работа №4, вариант 10")
    print("Анализ ориентации изображений")
    print("=" * 50)

    try:
        df = process_images(ANNOTATION_FILE)
        create_histogram(df, HISTOGRAM_FILE)
        print(f"Гистограмма сохранена как '{HISTOGRAM_FILE}'")

        # Сохранение результатов
        save_results(df, RESULT_FILE)
        print(f"Результаты сохранены в '{RESULT_FILE}'")

        # Вывод первых строк
        print("\nПервые 5 строк обработанных данных:")
        print(df.head())
        print("\nЛабораторная работа успешно завершена!")

    except Exception as e:
        print(f"Произошла ошибка: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from PIL import Image

DEFAULT_STEP = 16


def compute_brightness(path: Path) -> float:
    with Image.open(path) as image:
        return float(np.asarray(image.convert("L")).mean())


def measure_images(source: Path) -> tuple[list[str], list[dict[str, str | float]]]:
    with source.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or "absolute_path" not in reader.fieldnames:
            raise ValueError("В CSV нет столбца absolute_path")
        columns = [name for name in reader.fieldnames if name != "brightness"]
        rows: list[dict[str, str | float]] = []
        for row in reader:
            name = row["absolute_path"]
            if not name or None in row or None in row.values():
                raise ValueError(f"Некорректная строка CSV: {reader.line_num}")
            path = Path(name)
            if not path.is_absolute():
                path = source.parent / path
            try:
                brightness = compute_brightness(path)
            except OSError as error:
                print(f"{path}: {error}", file=sys.stderr)
                brightness = math.nan
            rows.append({**row, "brightness": brightness})
    rows.sort(key=lambda row: sort_key(float(row["brightness"])))
    return [*columns, "brightness"], rows


def sort_key(value: float) -> tuple[bool, float]:
    return math.isnan(value), 0.0 if math.isnan(value) else value


def write_results(
    path: Path, columns: list[str], rows: list[dict[str, str | float]]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "brightness": ""
                    if math.isnan(float(row["brightness"]))
                    else row["brightness"],
                }
            )


def histogram_bins(step: int) -> list[int]:
    return [*range(0, 255, step), 255]


def save_histogram(values: list[float], step: int, output: Path) -> None:
    bins = histogram_bins(step)
    figure, axes = plt.subplots(figsize=(12, 6))
    try:
        axes.hist([value for value in values if not math.isnan(value)], bins=bins)
        axes.set_xticks(bins[:-1])
        axes.set_xlabel("Диапазон яркости")
        axes.set_ylabel("Количество изображений")
        axes.set_title(f"Гистограмма распределения яркости (шаг={step})")
        figure.tight_layout()
        figure.savefig(output)
    finally:
        plt.close(figure)


def parse_step(value: str) -> int:
    step = int(value)
    if not 8 <= step <= 256:
        print(f"Допустимый шаг: 8–256. Используется {DEFAULT_STEP}.", file=sys.stderr)
        return DEFAULT_STEP
    return step


def main() -> None:
    parser = argparse.ArgumentParser(description="Гистограмма яркости изображений")
    parser.add_argument(
        "source", type=Path, nargs="?", default=Path("dataset_lab2.csv")
    )
    parser.add_argument("--range", dest="step", type=parse_step, default=DEFAULT_STEP)
    parser.add_argument("--csv", type=Path, default=Path("result_dataframe.csv"))
    parser.add_argument(
        "--histogram", type=Path, default=Path("brightness_histogram.png")
    )
    args = parser.parse_args()
    try:
        columns, rows = measure_images(args.source)
        save_histogram(
            [float(row["brightness"]) for row in rows], args.step, args.histogram
        )
        write_results(args.csv, columns, rows)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

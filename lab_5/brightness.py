import argparse
import csv
import logging
import math
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from PIL import Image

DEFAULT_STEP = 16
LOGGER = logging.getLogger(__name__)


def configure_logging(path: Path) -> None:
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    file = logging.FileHandler(path, encoding="utf-8")
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[console, file],
    )
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)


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
                LOGGER.warning("Пропущено %s: %s", path, error)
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


def parse_step(step: int) -> int:
    if not 8 <= step <= 256:
        LOGGER.warning(
            "Шаг %d вне диапазона 8–256. Используется %d.", step, DEFAULT_STEP
        )
        return DEFAULT_STEP
    return step


def main() -> None:
    parser = argparse.ArgumentParser(description="Гистограмма яркости изображений")
    parser.add_argument(
        "source", type=Path, nargs="?", default=Path("dataset_lab2.csv")
    )
    parser.add_argument("--range", dest="step", type=int, default=DEFAULT_STEP)
    parser.add_argument("--csv", type=Path, default=Path("result_dataframe.csv"))
    parser.add_argument(
        "--histogram", type=Path, default=Path("brightness_histogram.png")
    )
    parser.add_argument("--log", type=Path, default=Path("brightness.log"))
    args = parser.parse_args()
    if args.log.resolve() in {
        args.source.resolve(),
        args.csv.resolve(),
        args.histogram.resolve(),
    }:
        parser.error("Путь к логу должен отличаться от путей к данным и результатам")
    try:
        configure_logging(args.log)
    except OSError as error:
        parser.exit(1, f"{error}\n")
    try:
        step = parse_step(args.step)
        LOGGER.info("Чтение аннотации: %s", args.source)
        columns, rows = measure_images(args.source)
        values = [float(row["brightness"]) for row in rows]
        LOGGER.info("Изображений в аннотации: %d", len(values))
        LOGGER.debug(
            "Измерено: %d; шаг гистограммы: %d",
            sum(not math.isnan(v) for v in values),
            step,
        )
        save_histogram(values, step, args.histogram)
        LOGGER.info("Гистограмма сохранена: %s", args.histogram)
        write_results(args.csv, columns, rows)
        LOGGER.info("CSV сохранён: %s", args.csv)
    except (OSError, ValueError, csv.Error) as error:
        LOGGER.error("Обработка прервана: %s", error)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()

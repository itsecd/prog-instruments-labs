import argparse
import math
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).with_name("config")


def load_config(env, folder=CONFIG_DIR):
    if env not in ("dev", "prod"):
        raise ValueError("Выберите dev или prod")

    config = {"grades": {}, "report": {}}
    for name in ("base", env):
        path = folder / f"{name}.yaml"
        layer = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(layer, dict):
            raise ValueError(f"В {path.name} ожидаются разделы с настройками")
        for section, settings in layer.items():
            if section not in config or not isinstance(settings, dict):
                raise ValueError(f"Проверьте раздел {section} в {path.name}")
            config[section].update(settings)

    scale = config["grades"]
    report = config["report"]
    if set(scale) != {"minimum", "passing", "maximum"} or any(
        type(x) not in (int, float) or not math.isfinite(x) for x in scale.values()
    ):
        raise ValueError("Задайте минимум, проходной балл и максимум числами")
    if not scale["minimum"] < scale["passing"] <= scale["maximum"]:
        raise ValueError("Проходной балл должен быть выше минимума и не выше максимума")
    if set(report) != {"precision", "show_grades"} or type(report["show_grades"]) is not bool:
        raise ValueError("Проверьте настройки отчёта")
    if type(report["precision"]) is not int or not 0 <= report["precision"] <= 6:
        raise ValueError("Точность должна быть целым числом от 0 до 6")
    return config


def summarize(grades, scale):
    if not grades:
        raise ValueError("Введите хотя бы одну оценку")
    low, high = scale["minimum"], scale["maximum"]
    for grade in grades:
        if type(grade) not in (int, float) or not low <= grade <= high:
            raise ValueError(f"Оценки должны быть числами от {low} до {high}")
    passed = sum(grade >= scale["passing"] for grade in grades)
    return {
        "average": sum(grades) / len(grades),
        "passed": passed,
        "failed": len(grades) - passed,
    }


def main():
    parser = argparse.ArgumentParser(description="Статистика оценок")
    parser.add_argument("--env", choices=["dev", "prod"], default="prod")
    parser.add_argument("grades", nargs="+", type=float)
    args = parser.parse_args()
    try:
        config = load_config(args.env)
        result = summarize(args.grades, config["grades"])
    except (OSError, yaml.YAMLError, ValueError) as error:
        parser.error(str(error))

    report = config["report"]
    if report["show_grades"]:
        print("Оценки:", *args.grades)
    print(f"Средний балл: {result['average']:.{report['precision']}f}")
    print("Сдали:", result["passed"])
    print("Не сдали:", result["failed"])


if __name__ == "__main__":
    main()

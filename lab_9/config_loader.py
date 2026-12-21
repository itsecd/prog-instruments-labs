"""Загрузка, послойное объединение и проверка конфигурации."""

import math
from pathlib import Path

from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException


CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def validate_config(cfg):
    """Проверить значения перед численными вычислениями."""
    data = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    diff = data["differentiation"]
    integ = data["integration"]
    plot = data["plot"]

    if not is_number(diff["point"]):
        raise ValueError("differentiation.point: требуется конечное число")
    steps = diff["steps"]
    if not isinstance(steps, list) or not steps or not all(
        is_number(step) and step > 0 for step in steps
    ):
        raise ValueError("differentiation.steps: нужны положительные шаги")

    a, b = integ["lower"], integ["upper"]
    if not (is_number(a) and is_number(b) and a < b):
        raise ValueError("integration: нижняя граница должна быть меньше верхней")
    subdivisions = integ["subdivisions"]
    if not isinstance(subdivisions, list) or not subdivisions or not all(
        type(n) is int and n > 0 for n in subdivisions
    ):
        raise ValueError("integration.subdivisions: нужны положительные целые")

    for key in ("differentiation_size", "integration_size"):
        size = plot[key]
        if not isinstance(size, list) or len(size) != 2 or not all(
            is_number(value) and value > 0 for value in size
        ):
            raise ValueError(f"plot.{key}: нужны два положительных числа")
    for key in ("show", "save"):
        if type(plot[key]) is not bool:
            raise ValueError(f"plot.{key}: требуется true или false")
    if type(plot["dpi"]) is not int or plot["dpi"] < 1:
        raise ValueError("plot.dpi: требуется положительное целое")
    if not isinstance(plot["output_dir"], str) or not plot["output_dir"].strip():
        raise ValueError("plot.output_dir: требуется непустой путь")


def load_config(
    env: str = "prod", overrides: list[str] | None = None
) -> DictConfig:
    """Объединить base → dev/prod → параметры командной строки."""
    if env not in ("base", "dev", "prod"):
        raise ValueError(f"Неизвестный профиль: {env}")

    try:
        base = OmegaConf.load(CONFIG_DIR / "base.yaml")
        # Запрещаем опечатки: неизвестный ключ не будет добавлен.
        OmegaConf.set_struct(base, True)
        layers = [base]

        if env != "base":
            layers.append(OmegaConf.load(CONFIG_DIR / f"{env}.yaml"))
        if overrides:
            if any("=" not in item for item in overrides):
                raise ValueError("--set требует формат ключ=значение")
            layers.append(OmegaConf.from_dotlist(overrides))

        config = OmegaConf.merge(*layers)
        validate_config(config)
        OmegaConf.set_readonly(config, True)
        return config

    except OmegaConfBaseException as exc:
        raise ValueError(f"Некорректная конфигурация: {exc}") from exc

"""Общие настройки загрузчика и параметры выбранного окружения."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from omegaconf import OmegaConf

CONFIG_DIR = Path(__file__).with_name("configs")
ENVIRONMENTS = ("dev", "prod")


@dataclass
class Transfer:
    limit: int
    timeout: float
    chunk_size: int
    max_bytes: int

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if value <= 0 or not isfinite(value):
                raise ValueError(f"transfer.{name} должен быть положительным конечным числом")


@dataclass
class Settings:
    output: str
    log_level: str
    transfer: Transfer

    def __post_init__(self) -> None:
        if not self.output.strip():
            raise ValueError("Укажите папку для сохранения файлов в output")
        if self.log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"Неизвестный уровень логирования: {self.log_level}")


def load_settings(
    env: str = "prod",
    *,
    output: Path | None = None,
    limit: int | None = None,
    directory: Path = CONFIG_DIR,
) -> Settings:
    """Параметры командной строки имеют приоритет над обоими YAML-файлами."""
    if env not in ENVIRONMENTS:
        raise ValueError(f"Неизвестное окружение: {env}")

    config = OmegaConf.merge(
        OmegaConf.structured(Settings),
        OmegaConf.load(directory / "base.yaml"),
        OmegaConf.load(directory / f"{env}.yaml"),
    )
    if output is not None:
        config.output = str(output)
    if limit is not None:
        config.transfer.limit = limit
    return OmegaConf.to_object(config)

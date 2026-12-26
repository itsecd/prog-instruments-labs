"""Сборка настроек музыкального загрузчика из YAML-слоёв."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from omegaconf import DictConfig, OmegaConf

Profile = Literal["dev", "prod"]
CONFIG_DIR = Path(__file__).parent / "configs"


@dataclass(frozen=True, slots=True)
class AppConfig:
    profile: Profile
    catalog: Path
    output_dir: Path
    concurrency: int
    retries: int
    timeout_seconds: float
    logging_level: str


def _environment_overlay(environment: dict[str, str]) -> DictConfig:
    values: dict[str, dict[str, object]] = {"downloader": {}}
    mapping = {
        "MUSIC_CATALOG": ("catalog", str),
        "MUSIC_OUTPUT_DIR": ("output_dir", str),
        "MUSIC_CONCURRENCY": ("concurrency", int),
        "MUSIC_RETRIES": ("retries", int),
        "MUSIC_TIMEOUT": ("timeout_seconds", float),
        "MUSIC_LOG_LEVEL": ("logging_level", str),
    }
    for env_name, (config_name, converter) in mapping.items():
        if env_name in environment:
            try:
                values["downloader"][config_name] = converter(environment[env_name])
            except ValueError as error:
                raise ValueError(f"Некорректное значение {env_name}") from error
    return OmegaConf.create(values)


def load_config(
    profile: Profile = "dev",
    *,
    config_dir: Path = CONFIG_DIR,
    overrides: dict[str, object] | None = None,
    environment: dict[str, str] | None = None,
) -> AppConfig:
    """Объединяет base, профиль, переменные MUSIC_* и явные overrides."""
    if profile not in {"dev", "prod"}:
        raise ValueError("profile должен быть dev или prod")
    base = OmegaConf.load(config_dir / "base.yaml")
    profile_config = OmegaConf.load(config_dir / f"{profile}.yaml")
    env_values = os.environ if environment is None else environment
    merged = OmegaConf.merge(
        base,
        profile_config,
        _environment_overlay(dict(env_values)),
        OmegaConf.create(overrides or {}),
    )
    OmegaConf.resolve(merged)
    values = OmegaConf.to_container(merged, resolve=True)
    if not isinstance(values, dict) or not isinstance(values.get("downloader"), dict):
        raise TypeError("Некорректная структура YAML: нужен раздел downloader")
    downloader = values["downloader"]
    concurrency = int(downloader["concurrency"])
    retries = int(downloader["retries"])
    timeout = float(downloader["timeout_seconds"])
    level = str(downloader["logging_level"]).upper()
    if concurrency < 1 or retries < 1 or timeout <= 0:
        raise ValueError(
            "concurrency, retries и timeout_seconds должны быть положительными"
        )
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ValueError(f"Неизвестный уровень логирования: {level}")
    return AppConfig(
        profile=profile,
        catalog=Path(str(downloader["catalog"])),
        output_dir=Path(str(downloader["output_dir"])),
        concurrency=concurrency,
        retries=retries,
        timeout_seconds=timeout,
        logging_level=level,
    )

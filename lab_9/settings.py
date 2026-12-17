"""Load typed audio settings from defaults, a profile and explicit overrides."""

from dataclasses import dataclass
from pathlib import Path

from omegaconf import MISSING, OmegaConf


@dataclass
class Settings:
    count: int = MISSING
    min_duration: int = MISSING
    timeout: int = MISSING
    chunk_size: int = MISSING
    save_path: str = MISSING
    csv_path: str = MISSING


def load_settings(profile: str, overrides: dict) -> Settings:
    if profile not in ("dev", "prod"):
        raise ValueError("Неизвестный профиль")
    root = Path(__file__).resolve().parent
    merged = OmegaConf.merge(
        OmegaConf.structured(Settings),
        OmegaConf.load(root / "base.yaml"),
        OmegaConf.load(root / f"{profile}.yaml"),
        {k: v for k, v in overrides.items() if v is not None},
    )
    config = OmegaConf.to_object(merged)
    if not isinstance(config, Settings):
        raise TypeError("Ожидалась конфигурация Settings")
    if not 50 <= config.count <= 1000:
        raise ValueError("Количество должно быть от 50 до 1000")
    if config.min_duration < 0 or min(config.timeout, config.chunk_size) <= 0:
        raise ValueError("Проверьте длительность, тайм-аут и размер блока")
    if not config.save_path.strip() or not config.csv_path.strip():
        raise ValueError("Пути не могут быть пустыми")
    return config

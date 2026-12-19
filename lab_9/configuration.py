"""Загрузка и проверка послойной конфигурации приложения."""

from pathlib import Path

from omegaconf import OmegaConf

CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def load_config(profile: str, overrides: dict | None = None):
    """Объединить base, профиль и явно заданные параметры CLI."""
    if profile not in {"dev", "prod"}:
        raise ValueError(f"Неизвестный профиль: {profile}")
    config = OmegaConf.load(CONFIG_DIR / "base.yaml")
    OmegaConf.set_struct(config, True)
    config = OmegaConf.merge(
        config, OmegaConf.load(CONFIG_DIR / f"{profile}.yaml"), overrides or {}
    )
    for key in ("csv_file", "output"):
        value = config.paths[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"paths.{key} должен быть непустой строкой")
    for key in ("concurrency", "timeout"):
        value = config.download[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"download.{key} должен быть положительным числом")
    if not isinstance(config.download.concurrency, int):
        raise ValueError("download.concurrency должен быть целым числом")
    if config.logging.level not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
        raise ValueError("Неизвестный уровень логирования")
    return config

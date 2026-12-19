from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from omegaconf import MISSING, OmegaConf

ROOT = Path(__file__).resolve().parent
PROFILES = ("dev", "prod")


@dataclass
class Settings:
    limit: int = MISSING
    timeout: float = MISSING
    max_mib: int = MISSING
    output: str = MISSING
    log_level: str = MISSING

    def __post_init__(self) -> None:
        if not 1 <= self.limit <= 100:
            raise ValueError("limit должен быть от 1 до 100")
        if not isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout должен быть положительным")
        if self.max_mib <= 0:
            raise ValueError("max_mib должен быть положительным")
        if not self.output.strip():
            raise ValueError("Пустой путь output")
        if self.log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("Недопустимый log_level")


def load_settings(
    profile: str,
    limit: int | None = None,
    output: Path | None = None,
    directory: Path = ROOT / "config",
) -> Settings:
    if profile not in PROFILES:
        raise ValueError(f"Неизвестный профиль {profile}")
    overrides: dict[str, int | str] = {}
    if limit is not None:
        overrides["limit"] = limit
    if output is not None:
        overrides["output"] = str(output.resolve())
    merged = OmegaConf.merge(
        OmegaConf.structured(Settings),
        OmegaConf.load(directory / "base.yaml"),
        OmegaConf.load(directory / f"{profile}.yaml"),
        overrides,
    )
    result = OmegaConf.to_object(merged)
    if not isinstance(result, Settings):
        raise TypeError("Неверная структура конфигурации")
    return result

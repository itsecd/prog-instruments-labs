"""Layered YAML configuration loader (OmegaConf) with Pydantic validation."""

from pathlib import Path
from typing import Literal

from omegaconf import OmegaConf
from pydantic import BaseModel, Field

CONFIG_DIR = Path(__file__).resolve().parent / "config"


class AppSettings(BaseModel):
    name: str = Field(..., min_length=1)
    environment: Literal["dev", "prod"]


class CrawlerSettings(BaseModel):
    concurrency: int = Field(..., ge=1, le=5000)
    timeout_sec: float = Field(..., gt=0, le=120)
    connect_timeout_sec: float = Field(..., gt=0, le=60)
    ttl_dns_cache: int = Field(..., ge=0)
    allow_redirects: bool
    force_close: bool
    limit: int | None = Field(default=None, ge=1)


class HttpSettings(BaseModel):
    headers: dict[str, str]


class PathsSettings(BaseModel):
    input_csv: str = Field(..., min_length=1)
    output_json: str = Field(..., min_length=1)


class LoggingSettings(BaseModel):
    level: Literal["debug", "info", "warning", "error"]
    progress_step: int = Field(..., ge=1)


class AppConfig(BaseModel):
    app: AppSettings
    crawler: CrawlerSettings
    http: HttpSettings
    paths: PathsSettings
    logging: LoggingSettings


def load_config(
    env: str = "dev",
    config_dir: Path = CONFIG_DIR,
) -> AppConfig:
    """
    Load and merge YAML config layers:
    1. config.yaml (base)
    2. config.<env>.yaml (dev or prod)
    3. config.local.yaml (optional local overrides)
    """
    base_path = config_dir / "config.yaml"
    if not base_path.exists():
        raise FileNotFoundError(f"Base config not found: {base_path}")

    layers = [OmegaConf.load(base_path)]

    env_path = config_dir / f"config.{env}.yaml"
    if not env_path.exists():
        raise FileNotFoundError(f"Environment config not found: {env_path}")
    layers.append(OmegaConf.load(env_path))

    local_path = config_dir / "config.local.yaml"
    if local_path.exists():
        layers.append(OmegaConf.load(local_path))

    merged = OmegaConf.merge(*layers)
    raw_config = OmegaConf.to_container(merged, resolve=True)
    if not isinstance(raw_config, dict):
        raise ValueError("Merged configuration must be a mapping")

    return AppConfig(**raw_config)
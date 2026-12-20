"""Layered YAML configuration loader powered by OmegaConf.

Layer precedence (lowest to highest):
1. Structured schema defaults (``AppConfig``)
2. ``configs/base.yaml``
3. ``configs/<env>.yaml`` (``dev`` or ``prod``)
4. Optional ``local.yaml`` (if passed or present in ``config_dir``)
5. CLI dotlist overrides (e.g. ``compensation.tax_rate=0.15``)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from omegaconf import OmegaConf

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent / "configs"
SUPPORTED_ENVS = ("dev", "prod")


@dataclass
class CompanyConfig:
    name: str = "Acme Corp"
    environment: str = "base"
    debug: bool = False


@dataclass
class VacationConfig:
    default_days: int = 25
    fixed_payout_days: int = 5
    allow_payout: bool = True


@dataclass
class CompensationConfig:
    currency: str = "USD"
    tax_rate: float = 0.0
    default_hourly_rate: float = 50.0
    default_hours_worked: int = 10
    default_monthly_salary: float = 5000.0


@dataclass
class LoggingConfig:
    level: str = "INFO"
    log_to_file: bool = False
    file_path: str = "logs/payroll.log"


@dataclass
class EmployeeSeedConfig:
    name: str = ""
    role: str = "WORKER"
    kind: str = "salaried"
    hourly_rate: float | None = None
    hours_worked: int | None = None
    monthly_salary: float | None = None
    vacation_days: int | None = None


@dataclass
class AppConfig:
    company: CompanyConfig = field(default_factory=CompanyConfig)
    vacation: VacationConfig = field(default_factory=VacationConfig)
    compensation: CompensationConfig = field(default_factory=CompensationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    seed_employees: list[EmployeeSeedConfig] = field(default_factory=list)


def load_config(
    env: str = "dev",
    config_dir: Path | None = None,
    local_config: Path | None = None,
    overrides: list[str] | None = None,
) -> AppConfig:
    """Load, merge, resolve, and strictly validate layered YAML configuration."""
    if env not in SUPPORTED_ENVS:
        raise ValueError(
            f"Unsupported environment '{env}'. Choose from: {', '.join(SUPPORTED_ENVS)}"
        )

    cfg_dir = config_dir or DEFAULT_CONFIG_DIR
    base_path = cfg_dir / "base.yaml"
    env_path = cfg_dir / f"{env}.yaml"

    if not base_path.is_file():
        raise FileNotFoundError(f"Base config not found: {base_path}")
    if not env_path.is_file():
        raise FileNotFoundError(f"Environment config not found: {env_path}")

    layers = [
        OmegaConf.structured(AppConfig),
        OmegaConf.load(base_path),
        OmegaConf.load(env_path),
    ]

    candidate_local = local_config if local_config is not None else cfg_dir / "local.yaml"
    if candidate_local.is_file():
        layers.append(OmegaConf.load(candidate_local))

    if overrides:
        layers.append(OmegaConf.from_dotlist(overrides))

    merged = OmegaConf.merge(*layers)
    OmegaConf.resolve(merged)
    return cast(AppConfig, OmegaConf.to_object(merged))


def render_yaml(cfg: AppConfig) -> str:
    """Serialize a resolved ``AppConfig`` back to YAML text."""
    return OmegaConf.to_yaml(OmegaConf.structured(cfg))

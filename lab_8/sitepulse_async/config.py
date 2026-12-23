"""Layered YAML configuration loader."""

from __future__ import annotations

from pathlib import Path
from omegaconf import DictConfig, OmegaConf


def load_config(path: str | Path) -> DictConfig:
    """Load base.yaml and overlay the selected environment configuration."""
    config_path = Path(path)
    base_path = config_path.parent / "base.yaml"
    if not base_path.exists():
        raise FileNotFoundError(f"Base config not found: {base_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    return OmegaConf.merge(OmegaConf.load(base_path), OmegaConf.load(config_path))

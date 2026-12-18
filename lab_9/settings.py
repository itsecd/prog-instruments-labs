"""Load shared YAML settings and overlay one environment."""
from pathlib import Path

from omegaconf import OmegaConf

CONFIG_DIR = Path(__file__).resolve().with_name("configs")
PROFILES = ("dev", "prod")
GROUPS = ("category", "month")


def load_settings(profile: str) -> tuple[Path, str]:
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile: {profile}")

    base = OmegaConf.load(CONFIG_DIR / "base.yaml")
    override = OmegaConf.load(CONFIG_DIR / f"{profile}.yaml")
    config = OmegaConf.merge(base, override)
    csv_file = config.storage.csv_file
    group_by = config.summary.group_by

    if not isinstance(csv_file, str) or not csv_file.strip():
        raise ValueError("storage.csv_file must be a non-empty path")
    path = Path(csv_file)
    if path.is_absolute():
        raise ValueError("storage.csv_file must be relative to the project")
    if group_by not in GROUPS:
        raise ValueError("summary.group_by must be 'category' or 'month'")
    return CONFIG_DIR.parent / path, group_by

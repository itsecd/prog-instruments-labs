import os
from pathlib import Path
from omegaconf import OmegaConf

BASE_DIR = Path(__file__).resolve().parent


def load_config(env: str | None = None):
    env = env or os.getenv("APP_ENV", "dev")

    base = OmegaConf.load(BASE_DIR / "base.yaml")
    env_config = OmegaConf.load(BASE_DIR / f"{env}.yaml")

    config = OmegaConf.merge(base, env_config)
    OmegaConf.set_struct(config, True)

    return config
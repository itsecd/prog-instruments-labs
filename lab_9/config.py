from pathlib import Path
from typing import Iterable, Optional

from omegaconf import DictConfig, OmegaConf


CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def load_config(
    env: str = "dev",
    overrides: Optional[Iterable[str]] = None,
    config_dir: Path = CONFIG_DIR,
) -> DictConfig:
    base_path = config_dir / "base.yaml"
    if not base_path.exists():
        raise FileNotFoundError(f"Не найден базовый конфиг: {base_path}")

    env_path = config_dir / f"{env}.yaml"
    if not env_path.exists():
        raise FileNotFoundError(
            f"Увынск( Не найден конфиг окружения {env}: {env_path}. "
        )

    layers = [OmegaConf.load(base_path), OmegaConf.load(env_path)]

    if overrides:
        layers.append(OmegaConf.from_dotlist(list(overrides)))

    return OmegaConf.merge(*layers)

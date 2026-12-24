import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from omegaconf import MISSING, OmegaConf
from omegaconf.errors import OmegaConfBaseException
from weather import run

PROJECT = Path(__file__).resolve().parent
PROFILES = ("dev", "prod")


@dataclass
class Settings:
    endpoint: str = MISSING
    source: str = MISSING
    output: str = MISSING
    parallel: int = MISSING
    timeout: float = MISSING


def load_settings(profile: str, config_dir: Path) -> Settings:
    if profile not in PROFILES:
        raise ValueError(f"Неизвестный профиль: {profile}")
    config = OmegaConf.merge(
        OmegaConf.structured(Settings),
        OmegaConf.load(config_dir / "base.yaml"),
        OmegaConf.load(config_dir / f"{profile}.yaml"),
    )
    settings = OmegaConf.to_object(config)
    if not isinstance(settings, Settings):
        raise TypeError("Ожидалась конфигурация погоды")
    endpoint = urlsplit(settings.endpoint)
    if endpoint.scheme not in {"http", "https"} or not endpoint.hostname:
        raise ValueError("endpoint должен быть HTTP(S)-адресом")
    if not settings.source or not settings.output:
        raise ValueError("Нужны пути source и output")
    return settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Текущая погода по списку городов")
    parser.add_argument("--profile", choices=PROFILES, default="dev")
    parser.add_argument("--config-dir", type=Path, default=PROJECT / "config")
    args = parser.parse_args()
    try:
        settings = load_settings(args.profile, args.config_dir)
        status = run(
            PROJECT / settings.source,
            PROJECT / settings.output,
            settings.endpoint,
            settings.parallel,
            settings.timeout,
        )
    except (csv.Error, OSError, TypeError, ValueError, OmegaConfBaseException) as error:
        parser.exit(1, f"{error}\n")
    raise SystemExit(status)


if __name__ == "__main__":
    main()

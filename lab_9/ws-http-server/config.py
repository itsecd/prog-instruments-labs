import math
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def load_config(environment="dev", overrides=None):
    if environment not in {"dev", "prod"}:
        raise ValueError("Environment must be dev or prod")

    base = OmegaConf.load(CONFIG_DIR / "base.yaml")
    OmegaConf.set_struct(base, True)
    config = OmegaConf.merge(
        base,
        OmegaConf.load(CONFIG_DIR / f"{environment}.yaml"),
        OmegaConf.from_dotlist(overrides or []),
    )
    OmegaConf.resolve(config)
    validate_config(config)
    OmegaConf.set_readonly(config, True)
    return config


def validate_config(config: DictConfig):
    host = config.server.host
    if not isinstance(host, str) or not host.strip():
        raise ValueError("server.host must be a non-empty string")
    for key in ("http_port", "websocket_port"):
        port = config.server[key]
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError(f"server.{key} must be an integer from 1 to 65535")
    if config.server.http_port == config.server.websocket_port:
        raise ValueError("HTTP and WebSocket ports must differ")
    interval = config.broadcast.interval
    if (type(interval) not in (int, float)
            or not math.isfinite(interval) or interval <= 0):
        raise ValueError("broadcast.interval must be a positive finite number")
    date_format = config.broadcast.date_format
    if not isinstance(date_format, str) or not date_format:
        raise ValueError("broadcast.date_format must be a non-empty string")

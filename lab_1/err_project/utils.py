import json
from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)
        return data

def dump_config(cfg: dict[str, Any], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

def safe_get(d: dict[str, Any], key: str, default: Any = None) -> Any:  # noqa: ANN401
    return d.get(key, default)

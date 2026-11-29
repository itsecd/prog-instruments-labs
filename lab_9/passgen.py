"""Password generator with layered YAML configuration.

Adapted from github.com/soslan/passgen (MIT).
"""

import argparse
import random
import string
from pathlib import Path

from omegaconf import OmegaConf

CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def load_config(env="prod", overrides=None):
    """Merge base, environment profile, and CLI overrides."""
    if env not in ("dev", "prod"):
        raise ValueError("Unknown environment")
    cfg = OmegaConf.merge(
        OmegaConf.load(CONFIG_DIR / "base.yaml"),
        OmegaConf.load(CONFIG_DIR / f"{env}.yaml"),
        {"password": overrides or {}},
    )
    for name in ("length", "number"):
        value = cfg.password[name]
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    return cfg


def generate_password(cfg):
    """Generate one password according to the password config."""
    if cfg.case not in ("both", "lower", "upper"):
        raise ValueError("Invalid letter case")

    pools = []
    if cfg.punctuation:
        allowed = "".join(c for c in cfg.limit_punctuation if c in string.punctuation)
        if cfg.limit_punctuation and not allowed:
            raise ValueError("No valid punctuation characters")
        pools.append(allowed or string.punctuation)
    if cfg.digits:
        pools.append(string.digits)
    if cfg.letters and cfg.case in ("both", "upper"):
        pools.append(string.ascii_uppercase)
    if cfg.letters and cfg.case in ("both", "lower"):
        pools.append(string.ascii_lowercase)

    if not pools:
        raise ValueError("Invalid length or character settings")
    if cfg.length < len(pools):
        raise ValueError("Password too short for selected character groups")

    rng = random.SystemRandom()
    chars = [rng.choice(pool) for pool in pools]
    chars += [rng.choice(rng.choice(pools)) for _ in range(cfg.length - len(pools))]
    rng.shuffle(chars)
    return "".join(chars)


def main():
    parser = argparse.ArgumentParser(description="Generate random passwords")
    parser.add_argument("--env", choices=["dev", "prod"], default="prod")
    parser.add_argument("-l", "--length", type=int)
    parser.add_argument("-n", "--number", type=int)
    parser.add_argument("-p", "--punctuation", action="store_true", default=None)
    parser.add_argument("--limit-punctuation")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--no-digits", dest="digits", action="store_false", default=None)
    group.add_argument("--no-letters", dest="letters", action="store_false", default=None)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("-C", "--upper", dest="case", action="store_const", const="upper")
    group.add_argument("-c", "--lower", dest="case", action="store_const", const="lower")
    args = parser.parse_args()
    overrides = {k: v for k, v in vars(args).items() if k != "env" and v is not None}
    try:
        cfg = load_config(args.env, overrides).password
        for _ in range(cfg.number):
            print(generate_password(cfg))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

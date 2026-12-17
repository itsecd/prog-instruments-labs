import argparse
from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def load_config(env: str = "dev") -> DictConfig:
    config_dir = Path(__file__).parent / "configs"
    base_path = config_dir / "base.yaml"
    env_path = config_dir / f"{env}.yaml"

    if not base_path.exists():
        raise FileNotFoundError(f"Базовый конфиг не найден: {base_path}")
    if not env_path.exists():
        raise FileNotFoundError(f"Конфиг окружения не найден: {env_path}")

    base_cfg = OmegaConf.load(base_path)
    env_cfg = OmegaConf.load(env_path)

    # Послойное объединение: настройки env перекрывают настройки base
    merged_cfg: DictConfig = OmegaConf.merge(base_cfg, env_cfg)
    return merged_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск сервиса с послойным конфигом")
    parser.add_argument(
        "--env",
        choices=["dev", "prod"],
        default="dev",
        help="Окружение для запуска (dev или prod)",
    )
    args = parser.parse_args()

    cfg = load_config(args.env)

    print(f"=== Запуск приложения в режиме [{args.env.upper()}] ===")
    print(f"Сервер: {cfg.server.host}:{cfg.server.port} (debug={cfg.server.debug})")
    print(f"База данных: {cfg.database.path} (timeout={cfg.database.timeout}s)")
    print(f"Уровень логирования: {cfg.logging.level}")
    print("\nПолный итоговый конфиг (OmegaConf YAML):")
    print(OmegaConf.to_yaml(cfg))


if __name__ == "__main__":
    main()

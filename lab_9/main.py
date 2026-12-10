import os
from pathlib import Path

from omegaconf import OmegaConf


def load_config():
    """Загружает базовые настройки и дополняет их настройками выбранной среды."""
    config_dir = Path(__file__).parent / "configs"
    environment = os.getenv("APP_ENV", "dev")

    base_config = OmegaConf.load(config_dir / "base.yaml")
    env_config_path = config_dir / f"{environment}.yaml"

    if not env_config_path.exists():
        raise ValueError(
            f"Неизвестная среда: {environment}. Используйте APP_ENV=dev или APP_ENV=prod."
        )

    environment_config = OmegaConf.load(env_config_path)
    return OmegaConf.merge(base_config, environment_config)


def main():
    config = load_config()

    print("Приложение запущено")
    print(f"Среда: {config.app.environment}")
    print(f"Название: {config.app.name}")
    print(f"Режим отладки: {config.app.debug}")
    print(f"Уровень логирования: {config.logging.level}")
    print(f"Адрес сервера: {config.server.host}:{config.server.port}")


if __name__ == "__main__":
    main()

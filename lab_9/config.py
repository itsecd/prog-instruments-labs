"""Загрузка общих настроек и параметров выбранного окружения."""

from pathlib import Path

from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException
from yaml import YAMLError

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
ENVIRONMENTS = ("dev", "prod")
PATH_FIELDS = (
    "data_dir",
    "public_key",
    "private_key",
    "encrypted_key",
    "input_file",
    "encrypted_file",
    "output_file",
    "log_file",
)


class ConfigError(ValueError):
    """Ошибка настроек, которую можно показать пользователю."""


def load_layer(path: Path) -> DictConfig:
    """Читает один YAML-файл без вывода его содержимого при ошибке."""
    try:
        layer = OmegaConf.load(path)
    except FileNotFoundError:
        raise ConfigError(f"Файл {path.name} не найден") from None
    except OSError:
        raise ConfigError(f"Не удалось прочитать {path.name}") from None
    except (YAMLError, OmegaConfBaseException, ValueError, TypeError):
        raise ConfigError(f"Некорректный YAML в {path.name}") from None
    if not isinstance(layer, DictConfig):
        raise ConfigError(f"В {path.name} ожидается набор параметров")
    return layer


def validate(settings: dict) -> None:
    """Проверяет итоговые значения до открытия журналов и файлов данных."""
    for name in PATH_FIELDS:
        value = settings.get(name)
        if not isinstance(value, str) or not value.strip() or "\0" in value:
            raise ConfigError(f"Укажите непустой путь в {name}")
    bits = settings.get("aes_bits")
    if type(bits) is not int or bits not in (128, 192, 256):
        raise ConfigError("Допустимые значения aes_bits — 128, 192, 256")
    if settings.get("log_level") not in (
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    ):
        raise ConfigError("Недопустимый уровень log_level")
    for name in ("log_max_bytes", "log_backups"):
        if type(settings.get(name)) is not int or settings[name] <= 0:
            raise ConfigError(f"{name} должен быть положительным целым числом")


def load_config(env: str, overrides: dict, directory: Path = CONFIG_DIR) -> dict:
    """Объединяет base, окружение и явно заданные параметры команды."""
    if env not in ENVIRONMENTS:
        raise ConfigError("Выберите окружение dev или prod")
    base = load_layer(directory / "base.yaml")
    layer = load_layer(directory / f"{env}.yaml")
    try:
        OmegaConf.set_struct(base, True)
        merged = OmegaConf.merge(base, layer)
        settings = OmegaConf.to_container(merged, resolve=True, throw_on_missing=True)
    except (OmegaConfBaseException, ValueError, TypeError):
        raise ConfigError(
            f"Проверьте параметры и ссылки в base.yaml и {env}.yaml"
        ) from None
    if not isinstance(settings, dict):
        raise ConfigError("Ожидается набор параметров")
    # Пути из CLI остаются обычными строками, даже если в них есть символы ${...}.
    settings.update(overrides)
    validate(settings)
    return settings

"""Загрузка послойных YAML-конфигов и проверка настроек."""

from pathlib import Path
from typing import TypedDict, cast

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

from errors import SettingsError

PROJECT_DIR = Path(__file__).resolve().parent
CONFIG_DIR = PROJECT_DIR / "configs"

PATH_FIELDS = (
    "input_file",
    "encrypted_file",
    "decrypted_file",
    "symmetric_key",
    "public_key",
    "private_key",
)


class Settings(TypedDict):
    """Проверенные настройки криптосистемы."""

    key_size: int
    input_file: str
    encrypted_file: str
    decrypted_file: str
    symmetric_key: str
    public_key: str
    private_key: str


def parse_settings(data: object, source: str) -> Settings:
    """
    Проверяет данные из конфига и превращает их в Settings.

    :param data: объединённые данные конфигов
    :param source: имя конфига для сообщения об ошибке
    :return: проверенные настройки
    """
    if not isinstance(data, dict):
        raise SettingsError(source, "ожидается объект")
    raw = cast("dict[str, object]", data)

    key_size = raw.get("key_size")
    if not isinstance(key_size, int) or isinstance(key_size, bool):
        raise SettingsError(source, "поле key_size должно быть числом")
    if key_size not in (64, 128, 192):
        raise SettingsError(source, "key_size должен быть 64, 128 или 192")

    paths: dict[str, str] = {}
    for field in PATH_FIELDS:
        value = raw.get(field)
        if not isinstance(value, str):
            raise SettingsError(source, f"поле {field} должно быть строкой")
        paths[field] = value

    return Settings(
        key_size=key_size,
        input_file=paths["input_file"],
        encrypted_file=paths["encrypted_file"],
        decrypted_file=paths["decrypted_file"],
        symmetric_key=paths["symmetric_key"],
        public_key=paths["public_key"],
        private_key=paths["private_key"],
    )


def _load_layer(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise SettingsError(str(path), "файл не найден")
    try:
        return OmegaConf.to_container(OmegaConf.load(path), resolve=False) or {}
    except Exception as error:
        raise SettingsError(str(path), f"ошибка чтения YAML: {error}") from error


def _absolute_paths(settings: Settings) -> Settings:
    resolved: dict[str, str] = {}
    for field in PATH_FIELDS:
        path = Path(settings[field])
        if not path.is_absolute():
            path = PROJECT_DIR / path
        resolved[field] = str(path)
    return Settings(
        key_size=settings["key_size"],
        input_file=resolved["input_file"],
        encrypted_file=resolved["encrypted_file"],
        decrypted_file=resolved["decrypted_file"],
        symmetric_key=resolved["symmetric_key"],
        public_key=resolved["public_key"],
        private_key=resolved["private_key"],
    )


def load_settings(
    environment: str,
    config_dir: str | Path | None = None,
) -> Settings:
    """
    Загружает base.yaml, конфиг окружения и необязательный local.yaml.

    :param environment: имя окружения, например dev или prod
    :param config_dir: каталог с YAML-конфигами
    :return: объединённые проверенные настройки
    """
    directory = Path(config_dir) if config_dir is not None else CONFIG_DIR
    env_path = directory / f"{environment}.yaml"
    layers = [_load_layer(directory / "base.yaml"), _load_layer(env_path)]

    local_path = directory / "local.yaml"
    if local_path.exists():
        layers.append(_load_layer(local_path))

    try:
        merged = OmegaConf.merge(*layers)
        data = OmegaConf.to_container(merged, resolve=True)
    except OmegaConfBaseException as error:
        raise SettingsError(str(env_path), f"ошибка слияния: {error}") from error

    return _absolute_paths(parse_settings(data, str(env_path)))

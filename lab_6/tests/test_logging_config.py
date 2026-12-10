import json
import logging
from pathlib import Path
from unittest.mock import Mock

import pytest

import logging_config


@pytest.fixture
def isolated_logging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Mock]:
    """
    Создаёт изолированную конфигурацию журналирования
    :param tmp_path: Временный каталог для тестовых файлов
    :param monkeypatch: Фикстура для подмены путей и вызовов
    :return: Временный каталог и мок применения конфигурации
    """
    config = {
        "version": 1,
        "handlers": {
            "application_file": {
                "filename": "logs/application.log",
            },
            "error_file": {
                "filename": "logs/errors.log",
            },
            "console": {
                "class": "logging.StreamHandler",
            },
        },
    }
    config_path = tmp_path / "logging_config.json"
    config_path.write_text(
        json.dumps(config),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        logging_config,
        "__file__",
        str(tmp_path / "logging_config.py"),
    )
    config_mock = Mock()
    monkeypatch.setattr(
        logging_config.logging.config,
        "dictConfig",
        config_mock,
    )

    return tmp_path, config_mock


def test_utc_formatter_uses_utc() -> None:
    """
    Проверяет использование UTC при форматировании времени
    """
    formatter = logging_config.UTCFormatter(
        fmt="%(asctime)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    record = logging.LogRecord(
        "hybrid_crypto.test",
        logging.INFO,
        __file__,
        1,
        "Test message",
        (),
        None,
    )
    record.created = 0

    assert formatter.format(record) == "1970-01-01 00:00:00"


def test_utc_formatter_includes_log_level_and_message() -> None:
    """
    Проверяет отображение уровня и текста записи журнала
    """
    formatter = logging_config.UTCFormatter(
        fmt="%(levelname)s | %(message)s",
    )
    record = logging.LogRecord(
        "hybrid_crypto.test",
        logging.WARNING,
        __file__,
        15,
        "Configuration warning",
        (),
        None,
    )

    assert formatter.format(record) == "WARNING | Configuration warning"


def test_setup_logging_creates_log_directory(
    isolated_logging: tuple[Path, Mock],
) -> None:
    """
    Проверяет создание каталога для журналов
    :param isolated_logging: Изолированные пути и мок конфигурации
    """
    base_dir, config_mock = isolated_logging
    logs_dir = base_dir / "logs"

    assert not logs_dir.exists()

    logging_config.setup_logging()

    assert logs_dir.is_dir()
    config_mock.assert_called_once()


@pytest.mark.parametrize(
    "handler_name, filename",
    [
        ("application_file", "application.log"),
        ("error_file", "errors.log"),
    ],
)
def test_setup_logging_resolves_relative_log_paths(
    isolated_logging: tuple[Path, Mock],
    handler_name: str,
    filename: str,
) -> None:
    """
    Проверяет преобразование относительных путей журналов
    :param isolated_logging: Изолированные пути и мок конфигурации
    :param handler_name: Имя проверяемого обработчика журнала
    :param filename: Ожидаемое имя файла журнала
    """
    base_dir, config_mock = isolated_logging

    logging_config.setup_logging()

    config_mock.assert_called_once()
    config = config_mock.call_args.args[0]
    actual_path = config["handlers"][handler_name]["filename"]

    assert actual_path == str(base_dir / "logs" / filename)


def test_setup_logging_preserves_non_file_handler(
    isolated_logging: tuple[Path, Mock],
) -> None:
    """
    Проверяет сохранение обработчика без пути к файлу
    :param isolated_logging: Изолированные пути и мок конфигурации
    """
    _, config_mock = isolated_logging

    logging_config.setup_logging()

    config = config_mock.call_args.args[0]
    console_handler = config["handlers"]["console"]

    assert console_handler == {"class": "logging.StreamHandler"}


def test_setup_logging_rejects_missing_config_file(
    isolated_logging: tuple[Path, Mock],
) -> None:
    """
    Проверяет обработку отсутствующего файла конфигурации
    :param isolated_logging: Изолированные пути и мок конфигурации
    """
    base_dir, config_mock = isolated_logging
    (base_dir / "logging_config.json").unlink()

    with pytest.raises(FileNotFoundError):
        logging_config.setup_logging()

    config_mock.assert_not_called()


def test_setup_logging_rejects_invalid_json(
    isolated_logging: tuple[Path, Mock],
) -> None:
    """
    Проверяет обработку неверного формата JSON
    :param isolated_logging: Изолированные пути и мок конфигурации
    """
    base_dir, config_mock = isolated_logging
    (base_dir / "logging_config.json").write_text(
        '{"handlers": }',
        encoding="utf-8",
    )

    with pytest.raises(json.JSONDecodeError):
        logging_config.setup_logging()

    config_mock.assert_not_called()


def test_setup_logging_rejects_missing_handlers(
    isolated_logging: tuple[Path, Mock],
) -> None:
    """
    Проверяет обработку конфигурации без обработчиков
    :param isolated_logging: Изолированные пути и мок конфигурации
    """
    base_dir, config_mock = isolated_logging
    (base_dir / "logging_config.json").write_text(
        '{"version": 1}',
        encoding="utf-8",
    )

    with pytest.raises(KeyError, match="handlers"):
        logging_config.setup_logging()

    config_mock.assert_not_called()


def test_setup_logging_propagates_configuration_error(
    isolated_logging: tuple[Path, Mock],
) -> None:
    """
    Проверяет передачу ошибки применения конфигурации
    :param isolated_logging: Изолированные пути и мок конфигурации
    """
    _, config_mock = isolated_logging
    config_mock.side_effect = ValueError("Invalid logging configuration")

    with pytest.raises(ValueError, match="Invalid logging configuration"):
        logging_config.setup_logging()

    config_mock.assert_called_once()

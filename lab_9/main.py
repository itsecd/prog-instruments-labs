import argparse
import logging
from pathlib import Path
from typing import NoReturn

from cryptography.exceptions import UnsupportedAlgorithm

import scenario1
import scenario2
import scenario3
from config import ENVIRONMENTS, ConfigError, load_config
from logging_config import configure_logging

logger = logging.getLogger(__name__)


class CliParser(argparse.ArgumentParser):
    """Сообщает об ошибке без вывода переданных пользователем значений."""

    def error(self, message: str) -> NoReturn:
        if "--env" in message:
            self.exit(2, "Для --env выберите dev или prod.\n")
        self.exit(
            2, "Некорректные аргументы команды. Проверьте параметры через --help.\n"
        )


def argparsing(argv: list[str] | None = None) -> argparse.Namespace:
    """Разрешает --env до и после команды, пропуская незаданные параметры."""
    parser = CliParser(description="Hybrid cryptosystem")
    parser.add_argument(
        "--env", choices=ENVIRONMENTS, default="dev", help="По умолчанию dev"
    )
    subparsers = parser.add_subparsers(dest="scenario", required=True)
    gen = subparsers.add_parser(
        "gen", help="Generate keys", argument_default=argparse.SUPPRESS
    )
    enc = subparsers.add_parser(
        "enc", help="Encrypt file", argument_default=argparse.SUPPRESS
    )
    dec = subparsers.add_parser(
        "dec", help="Decrypt file", argument_default=argparse.SUPPRESS
    )
    for command in (gen, enc, dec):
        command.add_argument("--env", choices=ENVIRONMENTS)

    gen.add_argument("--ENC_PATH", dest="encrypted_key")
    gen.add_argument("--OPN_KEY_PATH", dest="public_key")
    gen.add_argument("--PRV_KEY_PATH", dest="private_key")
    gen.add_argument("--SIZE", dest="aes_bits", type=int)
    for command in (enc, dec):
        command.add_argument("--PRV_ASYM_KEY_PATH", dest="private_key")
        command.add_argument("--ENC_KEY_PATH", dest="encrypted_key")
        command.add_argument("--ENC_TXT_PATH", dest="encrypted_file")
    enc.add_argument("--TXT_PATH", dest="input_file")
    dec.add_argument("--DEC_TXT_PATH", dest="output_file")
    return parser.parse_args(argv)


def main() -> None:
    args = vars(argparsing())
    env = args.pop("env")
    scenario = args.pop("scenario")
    cfg = load_config(env, args)
    try:
        configure_logging(cfg)
    except OSError:
        logger.error("Не удалось создать или открыть журнал приложения")
        raise SystemExit(1) from None

    logger.info("Запуск приложения в окружении %s", env)
    logger.info("Выбрана команда %s", scenario)
    try:
        Path(cfg["data_dir"]).mkdir(parents=True, exist_ok=True)
    except OSError:
        logger.error("Не удалось создать каталог данных")
        raise SystemExit(1) from None

    if scenario == "gen":
        scenario1.run_scenario1(
            cfg["encrypted_key"], cfg["public_key"], cfg["private_key"], cfg["aes_bits"]
        )
    elif scenario == "enc":
        scenario2.run_scenario2(
            cfg["input_file"],
            cfg["private_key"],
            cfg["encrypted_key"],
            cfg["encrypted_file"],
        )
    elif scenario == "dec":
        scenario3.run_scenario3(
            cfg["encrypted_file"],
            cfg["private_key"],
            cfg["encrypted_key"],
            cfg["output_file"],
        )


if __name__ == "__main__":
    try:
        main()
    except ConfigError as exc:
        logger.error("Ошибка конфигурации — %s", exc)
        raise SystemExit(2) from None
    except OSError:
        # Операция и тип ошибки уже записаны в file_operation.
        raise SystemExit(1) from None
    except (ValueError, TypeError, UnsupportedAlgorithm):
        logger.error(
            "Некорректные данные. Проверьте размер ключа, формат ключей и входной файл."
        )
        raise SystemExit(1) from None
    # На границе CLI исключаем вывод произвольного текста исключения и трассировки.
    except Exception as exc:  # noqa: BLE001
        logger.error("Не удалось выполнить команду (%s)", type(exc).__name__)
        raise SystemExit(1) from None

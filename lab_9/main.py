import argparse
import logging
from typing import NoReturn

from cryptography.exceptions import UnsupportedAlgorithm

import scenario1
import scenario2
import scenario3
from logging_config import configure_logging

logger = logging.getLogger(__name__)


class CliParser(argparse.ArgumentParser):
    """Сообщает об ошибке без вывода переданных пользователем значений."""

    def error(self, message: str) -> NoReturn:
        logger.error("Некорректные аргументы команды. Проверьте параметры через --help.")
        self.exit(2)


def argparsing() -> argparse.Namespace:
    """
    Парсер аргументов командной строки.
    :return: объект с аргументами командной строки
    """

    parser = CliParser(description="Hybrid cryptosystem")
    subparsers = parser.add_subparsers(dest="scenario", required=True)

    gen_parser = subparsers.add_parser("gen", help="Generate keys")
    gen_parser.add_argument("--ENC_PATH", type=str, required=True)
    gen_parser.add_argument("--OPN_KEY_PATH", type=str, required=True)
    gen_parser.add_argument("--PRV_KEY_PATH", type=str, required=True)
    gen_parser.add_argument("--SIZE", type=int, required=True)

    enc_parser = subparsers.add_parser("enc", help="Encrypt file")
    enc_parser.add_argument("--TXT_PATH", type=str, required=True)
    enc_parser.add_argument("--PRV_ASYM_KEY_PATH", type=str, required=True)
    enc_parser.add_argument("--ENC_KEY_PATH", type=str, required=True)
    enc_parser.add_argument("--ENC_TXT_PATH", type=str, required=True)

    dec_parser = subparsers.add_parser("dec", help="Decrypt file")
    dec_parser.add_argument("--ENC_TXT_PATH", type=str, required=True)
    dec_parser.add_argument("--PRV_ASYM_KEY_PATH", type=str, required=True)
    dec_parser.add_argument("--ENC_KEY_PATH", type=str, required=True)
    dec_parser.add_argument("--DEC_TXT_PATH", type=str, required=True)

    return parser.parse_args()


def main() -> None:
    logger.info("Запуск приложения")
    args = argparsing()
    logger.info("Выбрана команда %s", args.scenario)
    if args.scenario == "gen":
        scenario1.run_scenario1(args.ENC_PATH, args.OPN_KEY_PATH, args.PRV_KEY_PATH, args.SIZE)
    elif args.scenario == "enc":
        scenario2.run_scenario2(
            args.TXT_PATH, args.PRV_ASYM_KEY_PATH, args.ENC_KEY_PATH, args.ENC_TXT_PATH
        )
    elif args.scenario == "dec":
        scenario3.run_scenario3(
            args.ENC_TXT_PATH, args.PRV_ASYM_KEY_PATH, args.ENC_KEY_PATH, args.DEC_TXT_PATH
        )


if __name__ == "__main__":
    try:
        configure_logging()
    except OSError:
        logger.error("Не удалось создать или открыть журнал приложения")
        raise SystemExit(1) from None
    try:
        main()
    except OSError:
        # Операция и тип ошибки уже записаны в file_operation.
        raise SystemExit(1) from None
    except (ValueError, TypeError, UnsupportedAlgorithm):
        logger.error("Некорректные данные. Проверьте размер ключа, формат ключей и входной файл.")
        raise SystemExit(1) from None
    # На границе CLI исключаем вывод произвольного текста исключения и трассировки.
    except Exception as exc:  # noqa: BLE001
        logger.error("Не удалось выполнить команду (%s)", type(exc).__name__)
        raise SystemExit(1) from None

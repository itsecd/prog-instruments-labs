import argparse
import logging
import time

from rsa_crypto import (
    unwrap_key,
    wrap_key,
    make_rsa_keys,
    read_private_key,
    dump_private_key,
    dump_public_key,
)
from io_utils import load_blob, load_json, dump_blob, dump_json
from logger_config import DEFAULT_LOG_FILE, LOG_LEVELS, setup_logging
from tdes_crypto import (
    decrypt_file_3des,
    encrypt_file_3des,
    make_3des_key,
)

logger = logging.getLogger(__name__)


def prompt_paths(settings: dict) -> dict:
    """
    Запрашивает у пользователя пути к ключам и обновляет настройки.

    :param settings: исходный словарь настроек
    :return: обновлённый словарь настроек
    """
    private = input(f"Путь к приватному ключу [{settings['private_key']}]: ")
    if private:
        settings["private_key"] = private

    public = input(f"Путь к публичному ключу [{settings['public_key']}]: ")
    if public:
        settings["public_key"] = public

    symmetric = input(f"Путь к симметричному ключу [{settings['symmetric_key']}]: ")
    if symmetric:
        settings["symmetric_key"] = symmetric

    changed = [
        name
        for name, value in (
            ("private_key", private),
            ("public_key", public),
            ("symmetric_key", symmetric),
        )
        if value
    ]
    logger.debug("Пути, введённые вручную: %s", changed or "нет")
    return settings


def generation_mode(settings: dict, settings_path: str) -> None:
    """
    Генерирует ключи гибридной криптосистемы.

    :param settings: словарь с настройками
    :param settings_path: путь к JSON-файлу настроек
    :return: None
    """
    settings = prompt_paths(settings)
    dump_json(settings_path, settings)
    logger.info("Настройки с путями к ключам сохранены в %s", settings_path)

    logger.info("[1/6] Генерация ключа 3DES")
    symmetric_key = make_3des_key(settings["key_size"])

    logger.info("[2/6] Генерация ключей RSA")
    private_key, public_key = make_rsa_keys()

    logger.info("[3/6] Сохранение закрытого ключа RSA")
    dump_private_key(private_key, settings["private_key"])

    logger.info("[4/6] Сохранение открытого ключа RSA")
    dump_public_key(public_key, settings["public_key"])

    logger.info("[5/6] Шифрование ключа 3DES открытым ключом RSA")
    encrypted_key = wrap_key(symmetric_key, public_key)

    logger.info("[6/6] Сохранение зашифрованного ключа 3DES")
    dump_blob(settings["symmetric_key"], encrypted_key)


def encryption_mode(settings: dict) -> None:
    """
    Шифрует файл гибридной криптосистемой.

    :param settings: словарь с настройками
    :return: None
    """
    logger.info("[1/4] Загрузка закрытого ключа RSA")
    private_key = read_private_key(settings["private_key"])

    logger.info("[2/4] Загрузка зашифрованного ключа 3DES")
    encrypted_key = load_blob(settings["symmetric_key"])

    logger.info("[3/4] Расшифрование ключа 3DES")
    symmetric_key = unwrap_key(encrypted_key, private_key)

    logger.info("[4/4] Шифрование файла алгоритмом 3DES")
    encrypt_file_3des(
        settings["input_file"],
        settings["encrypted_file"],
        symmetric_key,
    )


def decryption_mode(settings: dict) -> None:
    """
    Дешифрует файл гибридной криптосистемой.

    :param settings: словарь с настройками
    :return: None
    """
    logger.info("[1/4] Загрузка закрытого ключа RSA")
    private_key = read_private_key(settings["private_key"])

    logger.info("[2/4] Загрузка зашифрованного ключа 3DES")
    encrypted_key = load_blob(settings["symmetric_key"])

    logger.info("[3/4] Расшифрование ключа 3DES")
    symmetric_key = unwrap_key(encrypted_key, private_key)

    logger.info("[4/4] Дешифрование файла алгоритмом 3DES")
    decrypt_file_3des(
        settings["encrypted_file"],
        settings["decrypted_file"],
        symmetric_key,
    )


def main() -> None:
    """
    Запускает выбранный режим программы.
    """
    parser = argparse.ArgumentParser()

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--gen", "--generation", dest="generation")
    group.add_argument("--enc", "--encryption", dest="encryption")
    group.add_argument("--dec", "--decryption", dest="decryption")

    parser.add_argument("--private-key", dest="private_key")
    parser.add_argument("--public-key", dest="public_key")
    parser.add_argument("--symmetric-key", dest="symmetric_key")
    parser.add_argument("--key-size", dest="key_size", type=int, choices=(64, 128, 192))
    parser.add_argument(
        "--log-level",
        dest="log_level",
        default="INFO",
        choices=LOG_LEVELS,
        help="уровень сообщений в консоли (в файл всегда пишется DEBUG)",
    )
    parser.add_argument(
        "--log-file",
        dest="log_file",
        default=DEFAULT_LOG_FILE,
        help="путь к файлу журнала",
    )

    args = parser.parse_args()
    setup_logging(args.log_level, args.log_file)

    try:
        mode = (
            args.generation is not None,
            args.encryption is not None,
            args.decryption is not None,
        )
        settings_path = args.generation or args.encryption or args.decryption
        settings = load_json(settings_path)
        logger.info("Настройки загружены из %s", settings_path)

        overrides = {
            name: value
            for name, value in (
                ("private_key", args.private_key),
                ("public_key", args.public_key),
                ("symmetric_key", args.symmetric_key),
                ("key_size", args.key_size),
            )
            if value is not None
        }
        if overrides:
            logger.info(
                "Параметры из командной строки заменяют настройки: %s",
                ", ".join(overrides),
            )
            settings.update(overrides)

        started = time.perf_counter()
        match mode:
            case (True, False, False):
                logger.info("Режим генерации ключей")
                generation_mode(settings, settings_path)
                logger.info("Генерация завершена")
            case (False, True, False):
                logger.info("Режим шифрования")
                encryption_mode(settings)
                logger.info("Шифрование завершено")
            case (False, False, True):
                logger.info("Режим дешифрования")
                decryption_mode(settings)
                logger.info("Дешифрование завершено")
        logger.debug("Режим выполнен за %.3f с", time.perf_counter() - started)
    except KeyError as error:
        logger.error("В файле настроек нет обязательного поля %s", error)
        raise SystemExit(1) from error
    except (FileNotFoundError, OSError, ValueError) as error:
        logger.error("Ошибка: %s", error)
        raise SystemExit(1) from error
    except Exception:
        logger.critical("Непредвиденная ошибка, работа прервана", exc_info=True)
        raise


if __name__ == "__main__":
    main()

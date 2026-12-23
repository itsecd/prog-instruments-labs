"""Точка входа: генерация ключей, шифрование и дешифрование файла."""

import argparse

from io_utils import dump_blob, load_blob
from rsa_crypto import (
    dump_private_key,
    dump_public_key,
    make_rsa_keys,
    read_private_key,
    unwrap_key,
    wrap_key,
)
from settings import Settings, load_settings
from tdes_crypto import (
    decrypt_file_3des,
    encrypt_file_3des,
    make_3des_key,
)


def generation_mode(settings: Settings) -> None:
    """
    Генерирует ключи гибридной криптосистемы.

    :param settings: словарь с настройками
    :return: None
    """
    print("[1/6] Генерация ключа 3DES")
    symmetric_key = make_3des_key(settings["key_size"])

    print("[2/6] Генерация ключей RSA")
    private_key, public_key = make_rsa_keys()

    print("[3/6] Сохранение закрытого ключа RSA")
    dump_private_key(private_key, settings["private_key"])

    print("[4/6] Сохранение открытого ключа RSA")
    dump_public_key(public_key, settings["public_key"])

    print("[5/6] Шифрование ключа 3DES открытым ключом RSA")
    encrypted_key = wrap_key(symmetric_key, public_key)

    print("[6/6] Сохранение зашифрованного ключа 3DES")
    dump_blob(settings["symmetric_key"], encrypted_key)

    print("Генерация завершена")


def encryption_mode(settings: Settings) -> None:
    """
    Шифрует файл гибридной криптосистемой.

    :param settings: словарь с настройками
    :return: None
    """
    print("[1/4] Загрузка закрытого ключа RSA")
    private_key = read_private_key(settings["private_key"])

    print("[2/4] Загрузка зашифрованного ключа 3DES")
    encrypted_key = load_blob(settings["symmetric_key"])

    print("[3/4] Расшифрование ключа 3DES")
    symmetric_key = unwrap_key(encrypted_key, private_key)

    print("[4/4] Шифрование файла алгоритмом 3DES")
    encrypt_file_3des(
        settings["input_file"],
        settings["encrypted_file"],
        symmetric_key,
    )

    print("Шифрование завершено")


def decryption_mode(settings: Settings) -> None:
    """
    Дешифрует файл гибридной криптосистемой.

    :param settings: словарь с настройками
    :return: None
    """
    print("[1/4] Загрузка закрытого ключа RSA")
    private_key = read_private_key(settings["private_key"])

    print("[2/4] Загрузка зашифрованного ключа 3DES")
    encrypted_key = load_blob(settings["symmetric_key"])

    print("[3/4] Расшифрование ключа 3DES")
    symmetric_key = unwrap_key(encrypted_key, private_key)

    print("[4/4] Дешифрование файла алгоритмом 3DES")
    decrypt_file_3des(
        settings["encrypted_file"],
        settings["decrypted_file"],
        symmetric_key,
    )

    print("Дешифрование завершено")


def build_parser() -> argparse.ArgumentParser:
    """
    Создаёт парсер аргументов командной строки.

    :return: настроенный парсер
    """
    parser = argparse.ArgumentParser(
        description="Гибридная криптосистема RSA + 3DES",
    )
    parser.add_argument("mode", choices=("gen", "enc", "dec"))
    parser.add_argument(
        "--env",
        choices=("dev", "prod"),
        default="dev",
        help="набор настроек из configs/<env>.yaml",
    )
    return parser


def main() -> None:
    """Запускает выбранный режим программы."""
    args = build_parser().parse_args()

    try:
        settings = load_settings(args.env)

        if args.mode == "gen":
            print(f"Режим генерации ключей ({args.env})")
            generation_mode(settings)
        elif args.mode == "enc":
            print(f"Режим шифрования ({args.env})")
            encryption_mode(settings)
        else:
            print(f"Режим дешифрования ({args.env})")
            decryption_mode(settings)
    except (OSError, ValueError) as error:
        print(f"Ошибка: {error}")
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()

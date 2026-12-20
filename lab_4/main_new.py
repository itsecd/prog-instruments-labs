import argparse

from utils import load_config
from encryption import encrypt
from generation import generate
from decryption import decrypt

DEFAULT_CONFIG_PATH = "settings.json"


def parse_arguments() -> argparse.Namespace:
    """
    Функция, которая парсит аргументы командной строки

    :return: аргументы командной строки
    """
    parser = argparse.ArgumentParser()

    group = parser.add_mutually_exclusive_group(required=True)

    group.add_argument("-g", "--generation", action="store_true", help="Режим генерации ключей")
    group.add_argument("-e", "--encryption", action="store_true", help="Режим шифрования данных")
    group.add_argument("-d", "--decryption", action="store_true", help="Режим дешифрования данных")

    parser.add_argument("--input", help="Путь к исходному файлу")
    parser.add_argument("--output", help="Путь к выходному файлу")
    parser.add_argument("--sym_key", help="Путь к симметричному ключу")
    parser.add_argument("--public_key", help="Путь к открытому RSA ключу")
    parser.add_argument("--private_key", help="Путь к закрытому RSA ключу")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Путь к файлу конфигурации")

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    
    settings = load_config(args.config)
    
    path_file = args.input or settings.get("initial_file")
    path_sym_key = args.sym_key or settings.get("symmetric_key")
    path_public_key = args.public_key or settings.get("public_key")
    path_private_key = args.private_key or settings.get("private_key")
    
    if args.generation:
        generate(path_sym_key, path_public_key, path_private_key)
    elif args.encryption:
        encrypt(
            path_file, 
            path_public_key, 
            path_sym_key, 
            args.output or settings.get("encrypted_file")
        )
    elif args.decryption:
        decrypt(
            args.input or settings.get("encrypted_file"),
            path_private_key,
            path_sym_key,
            args.output or settings.get("decrypted_file")
        )


if __name__ == "__main__":
    main()
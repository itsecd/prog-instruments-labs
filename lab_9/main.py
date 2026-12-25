import argparse

import asym
import keygen
import sym
import util
from config import load_config


def parse_args():
    """
    Парсинг аргументов командной строки:
    - Выбор одного из трёх режимов работы (-gen / -enc / -dec)
    - Выбор окружения конфига (--env dev | prod)
    - Необязательное переопределение алгоритма (-cam / -aes)
    - Необязательные точечные переопределения параметров (-o key=value)
    """
    parser = argparse.ArgumentParser()

    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "-gen",
        "--generation",
        action="store_true",
        help="Запускает режим генерации ключей",
    )
    mode_group.add_argument(
        "-enc",
        "--encryption",
        action="store_true",
        help="Запускает режим шифрования",
    )
    mode_group.add_argument(
        "-dec",
        "--decryption",
        action="store_true",
        help="Запускает режим дешифрования",
    )

    algo_group = parser.add_mutually_exclusive_group(required=False)
    algo_group.add_argument(
        "-cam",
        "--camellia",
        action="store_true",
        help="Переопределяет алгоритм из конфига на Camellia",
    )
    algo_group.add_argument(
        "-aes",
        "--aes",
        action="store_true",
        help="Переопределяет алгоритм из конфига на AES",
    )

    parser.add_argument(
        "--env",
        default="dev",
        help="Имя слоя конфигурации окружения (например, dev или prod). По умолчанию: dev",
    )
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        help="Переопределение параметра конфига в формате key=value (можно указать несколько раз)",
    )

    return parser.parse_args()


def main():
    try:
        args = parse_args()

        overrides = list(args.override)
        if args.camellia:
            overrides.append("symmetric.algorithm=camellia")
        elif args.aes:
            overrides.append("symmetric.algorithm=aes")

        cfg = load_config(env=args.env, overrides=overrides)

        paths = cfg.paths
        sym_cfg = cfg.symmetric
        asym_cfg = cfg.asymmetric

        if args.generation:
            sym_key = keygen.volshebniy_kluch(int(sym_cfg.key_length))
            keygen.asym_keygen(
                paths.public_key,
                paths.secret_key,
                key_size=int(asym_cfg.rsa_key_size),
                public_exponent=int(asym_cfg.public_exponent),
            )
            encrypted_key = asym.encrypt_with_public_key(
                sym_key,
                paths.public_key,
                hash_algorithm=str(asym_cfg.hash_algorithm),
            )
            util.write_file(paths.symmetric_key, encrypted_key)
            print(
                f"[{args.env}] Ключи сгенерированы "
                f"(sym={sym_cfg.key_length} бит, RSA={asym_cfg.rsa_key_size} бит) -> {paths.base_dir}"
            )
            return

        encrypted_key = util.read_file(paths.symmetric_key)
        sym_key = asym.decrypt_with_private_key(
            encrypted_key,
            paths.secret_key,
            hash_algorithm=str(asym_cfg.hash_algorithm),
        )
        cipher_algo = sym.get_cipher_algorithm(str(sym_cfg.algorithm))

        if args.encryption:
            ciphertext = sym.encrypt_data(
                paths.initial_file,
                sym_key,
                cipher_algo,
                block_size=int(sym_cfg.block_size),
                iv_size=int(sym_cfg.iv_size),
            )
            util.write_file(paths.cipher_text, ciphertext)
            print(
                f"[{args.env}] Файл зашифрован ({sym_cfg.algorithm}) -> {paths.cipher_text}"
            )
        else:
            plaintext = sym.decrypt_data(
                paths.cipher_text,
                sym_key,
                cipher_algo,
                block_size=int(sym_cfg.block_size),
                iv_size=int(sym_cfg.iv_size),
            )
            util.write_file(paths.decrypted_file, plaintext)
            print(
                f"[{args.env}] Файл расшифрован ({sym_cfg.algorithm}) -> {paths.decrypted_file}"
            )

    except Exception as e:
        print(f"В ходе работы произошла ошибка {e}")


if __name__ == "__main__":
    main()

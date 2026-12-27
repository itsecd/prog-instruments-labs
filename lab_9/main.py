from typing import Literal

from decryption import decrypt
from encryption import encrypt
from key_gen import generate_keys
from loguru import logger
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException


@logger.catch(exclude=(FileNotFoundError, PermissionError))
def main(settings: dict[str, str | int | bytes], mode: Literal["gen", "enc", "dec"]) -> None:
    """
    Точка входа в логику программы
    Args:
        settings (dict): Параметры приложения
        mode (str): Режим работы программы
    """
    match mode:
        case "gen":
            generate_keys(settings)
        case "enc":
            encrypt(settings)
        case "dec":
            decrypt(settings)


if __name__ == "__main__":
    import argparse
    import os
    import sys

    parser = argparse.ArgumentParser()

    parser.add_argument('--profile', choices=('dev', 'prod'), default='prod', help='Профиль с параметрами')

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('-gen', '--generation', action='store_const', const='gen', dest='mode', help='Запускает режим генерации ключей')
    group.add_argument('-enc', '--encryption', action='store_const', const='enc', dest='mode', help='Запускает режим шифрования')
    group.add_argument('-dec', '--decryption', action='store_const', const='dec', dest='mode', help='Запускает режим дешифрования')

    args = parser.parse_args()

    CONFIGS = f"{os.path.dirname(__file__)}/configs"
    try:
        base_conf = OmegaConf.load(f"{CONFIGS}/base.yaml")
        profile_conf = OmegaConf.load(f"{CONFIGS}/{args.profile}.yaml")
        conf = OmegaConf.merge(base_conf, profile_conf)
        conf.settings["3des_init_vector"]= bytes(conf.settings["3des_init_vector"])
        OmegaConf.set_struct(conf, True)

        logger.remove()
        logger.add(sys.stderr, level=conf.log_level)

        main(conf.settings, args.mode)
    except FileNotFoundError as e:
        logger.error("File {file} not found!", file=e.filename)
    except PermissionError as e:
        logger.error("Permission denied: {file}", file=e.filename)
    except OmegaConfBaseException as e:
        logger.error("Config error: {exception}", exception=e)

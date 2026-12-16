import json
import logging


from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives import serialization


logger = logging.getLogger("hybrid_crypto.management")



def read_json_file(json_file : str) -> tuple[dict | None, str | None]:
    """
    Чтение JSON-файла
    :param json_file: Путь к JSON-файлу
    :return: Данные из JSON-файла и сообщение об ошибке
    """
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
            return json_data, None
    except FileNotFoundError:
        logger.error("JSON file reading failed: file not found")
        return None, "Файл настроек не найден"
    except json.JSONDecodeError:
        logger.error("JSON file reading failed: invalid JSON format")
        return None, "Некорректный формат JSON-файла"
    except OSError as error:
        logger.error(
            "JSON file reading failed: error_type=%s",
            type(error).__name__,
        )
        return None, "Не удалось прочитать файл настроек"

def load_settings(settings_file : str = "settings.json")->tuple[dict | None, str | None]:
    """
    Загружает настройки из JSON-файла
    Если файл не найден или неполный, возвращает None и сообщение об ошибке
    :param settings_file: JSON-файл с необходимыми настройками
    :return: полученные настройки и сообщение об ошибке - пустое если всё хорошо
    """

    settings, error = read_json_file(settings_file)
    if error is not None:
        return None, error

    if not isinstance(settings, dict) or not settings:
        logger.error(
            "Settings loading failed: empty or invalid configuration"
        )
        return None, "Некорректные или пустые настройки"

    logger.debug("Application settings loaded successfully")

    return settings, None


def write_in_file_pem(path : str, pem : bytes)->None:
    """
    Запись в pem файл
    :param path: Путь к файлу
    :param pem: Формат ключа
    :return: Ничего
    """

    with open(path, 'wb') as f:
        f.write(pem)



def read_pem_file(path : str, public: bool = False)->rsa.RSAPrivateKey | rsa.RSAPublicKey:
    """
    Чтение pem файла
    :param path: Путь к файлу
    :return: RSA ключ (открытый или закрытый)
    """
    with open(path, 'rb') as f:
        pem_data = f.read()

    if public:
        return serialization.load_pem_public_key(pem_data)

    return serialization.load_pem_private_key(
        pem_data,
        password=None
    )

def read_and_write_in_file(path : str, mode : str, data : bytes | None = None)-> None | bytes:
    """
    Чтение или запись в файл
    :param path: Путь к файлу
    :param mode: Режим работы с файлом
    :param data: Данные для запись в файл (необязательно)
    :return: Прочитанные данные либо ничего
    """

    if mode == 'wb':
        if data is None:
            raise ValueError("No data provided for writing")

        with open(path, 'wb') as f:
            f.write(data)

        return None

    if mode == 'rb':
        with open(path, 'rb') as f:
            return f.read()

    raise ValueError("Unsupported file mode")
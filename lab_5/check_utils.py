import string
from typing import Any
from loguru import logger


LIBRARY = string.ascii_uppercase + string.digits + string.ascii_lowercase + '_'


def check_login(login: str) -> bool:
    """
    Checks the validity of the login.

    Args:
        login (str): Login string.

    Returns:
        bool: True if the login is valid and false otherwise.
    """

    if not (3 <= len(login) <= 20):
        logger.warning("Login '{}' failed verification: the length is not between 3 and 20", login)
        return False

    for char in login:
        if char not in LIBRARY:
            logger.warning("Login '{}' failed verification: contains an invalid character {}", login, char)
            return False
    
    return True


def check_secure_user_data(user_info: Any, login: str) -> bool:
    """
    Checks if the salt and hash storage structure has been changed.

    Args:
        user_info (Any): Information stored in the .json file.
        login (str): Login string.

    Returns:
        bool: True if the structure has not been changed, false in other cases.
    """

    if not isinstance(user_info, dict) or "salt" not in user_info or "hash" not in user_info:
        logger.error("Database structure error for user '{}': missing 'salt' or 'hash' fields. Please inform minialbina", login)
        return False

    if len(user_info["salt"]) != 32 or len(user_info["hash"]) != 64:
        logger.error("Database integrity violation for user '{}': invalid salt or hash length. Please inform minialbina", login)
        return False
    
    return True


def check_unsecure_user_data(user_info: Any, login: str) -> bool:
    """
    Checks if the hash storage structure has been changed.

    Args:
        user_info (Any): Information stored in the .json file.
        login (str): Login string.

    Returns:
        bool: True if the structure has not been changed, false in other cases.
    """

    if not isinstance(user_info, str):
        logger.error("Database structure error for user '{}'. Please inform minialbina", login)
        return False

    if len(user_info) != 64:
        logger.error("Database integrity violation for user '{}': invalid hash length. Please inform minialbina", login)
        return False
    
    return True
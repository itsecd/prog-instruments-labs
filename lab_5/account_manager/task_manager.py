"""Educational account manager with privacy-conscious application logging."""

import json
import logging
import logging.config
from pathlib import Path

users_file = "users.json"
logger = logging.getLogger(__name__)


def configure_logging():
    """Configure logging once at the application entry point."""
    config_path = Path(__file__).with_name("logging.json")
    with config_path.open("r", encoding="utf-8") as config_file:
        config = json.load(config_file)
    logging.config.dictConfig(config)


def load_users():
    try:
        with open(users_file, "r", encoding="utf-8") as source:
            users = json.load(source)
    except (OSError, json.JSONDecodeError) as error:
        logger.error(
            "User storage could not be read: error_type=%s", type(error).__name__
        )
        raise
    logger.debug("User storage loaded: record_count=%d", len(users))
    return users


def save_users(users):
    try:
        with open(users_file, "w", encoding="utf-8") as destination:
            json.dump(users, destination)
    except OSError as error:
        logger.error(
            "User storage could not be written: error_type=%s", type(error).__name__
        )
        raise
    logger.debug("User storage saved: record_count=%d", len(users))


def register_user(username, password, email):
    users = load_users()
    for user in users:
        if user["username"] == username:
            logger.warning("Registration rejected: username is already in use")
            return False
    users.append(
        {"username": username, "password": password, "email": email, "role": "user"}
    )
    save_users(users)
    logger.info("User registration completed")
    return True


def login(username, password):
    users = load_users()
    for user in users:
        if user["username"] == username and user["password"] == password:
            logger.info("User authentication succeeded")
            return True
    logger.warning("User authentication failed: invalid credentials")
    return False


def change_password(username, old_password, new_password):
    users = load_users()
    for user in users:
        if user["username"] == username:
            if user["password"] == old_password:
                user["password"] = new_password
                save_users(users)
                logger.info("Password change completed")
                return True
            logger.warning("Password change rejected: invalid credentials")
            return False
    logger.warning("Password change rejected: user was not found")
    return False


def get_user_info(username):
    users = load_users()
    for user in users:
        if user["username"] == username:
            logger.info("User information request succeeded")
            return {
                "username": user["username"],
                "email": user["email"],
                "role": user["role"],
            }
    logger.warning("User information request failed: user was not found")
    return None


def delete_user(username, password):
    users = load_users()
    for i in range(len(users)):
        if users[i]["username"] == username:
            if users[i]["password"] == password:
                users.pop(i)
                save_users(users)
                logger.info("User account deletion completed")
                return True
            logger.warning("User account deletion rejected: invalid credentials")
            return False
    logger.warning("User account deletion rejected: user was not found")
    return False


def main():
    configure_logging()
    logger.info("Account manager started")
    print("1. Register")
    print("2. Login")
    print("3. Change password")
    print("4. Get user info")
    print("5. Delete account")

    choice = input("Choice: ")

    if choice == "1":
        username = input("Username: ")
        password = input("Password: ")
        email = input("Email: ")
        if register_user(username, password, email):
            print("Registered!")
        else:
            print("User exists!")

    elif choice == "2":
        username = input("Username: ")
        password = input("Password: ")
        if login(username, password):
            print("Logged in!")
        else:
            print("Invalid credentials!")

    elif choice == "3":
        username = input("Username: ")
        old_pass = input("Old password: ")
        new_pass = input("New password: ")
        if change_password(username, old_pass, new_pass):
            print("Password changed!")
        else:
            print("Failed!")

    elif choice == "4":
        username = input("Username: ")
        info = get_user_info(username)
        if info:
            print(info)
        else:
            print("User not found!")

    elif choice == "5":
        username = input("Username: ")
        password = input("Password: ")
        if delete_user(username, password):
            print("Account deleted!")
        else:
            print("Failed!")
    else:
        logger.warning("Menu selection rejected: unsupported operation")


if __name__ == "__main__":
    main()

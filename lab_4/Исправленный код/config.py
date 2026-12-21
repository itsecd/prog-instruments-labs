"""Configuration loading and validation for the hybrid cryptosystem."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ConfigurationError(ValueError):
    """Raised when the application configuration is missing or invalid."""


@dataclass(frozen=True)
class FilePaths:
    source: Path
    encrypted: Path
    decrypted: Path


@dataclass(frozen=True)
class UserKeyPaths:
    public: Path
    private: Path


@dataclass(frozen=True)
class AppConfig:
    files: FilePaths
    symmetric_key: Path
    encrypted_keys_dir: Path
    users: dict[str, UserKeyPaths]

    def encrypted_session_key_path(self, username: str) -> Path:
        """Return the encrypted session-key path for a configured user."""
        if username not in self.users:
            raise ConfigurationError(f"User '{username}' is not configured")
        return self.encrypted_keys_dir / f"{username}_session_key.enc"


def _resolve_path(value: Any, *, field_name: str, base_dir: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"'{field_name}' must be a non-empty path string")

    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path


def load_config(path: str | Path = "settings.json") -> AppConfig:
    """Load and validate settings.json.

    Relative paths are resolved against the directory containing the config file,
    rather than against the process's current working directory.
    """
    config_path = Path(path).expanduser().resolve()

    try:
        with config_path.open("r", encoding="utf-8") as config_file:
            raw_config = json.load(config_file)
    except FileNotFoundError as exc:
        raise ConfigurationError(f"Configuration file not found: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigurationError(
            f"Invalid JSON in configuration file '{config_path}': {exc}"
        ) from exc

    if not isinstance(raw_config, dict):
        raise ConfigurationError("The configuration root must be a JSON object")

    base_dir = config_path.parent
    raw_files = raw_config.get("files")
    raw_users = raw_config.get("users")

    if not isinstance(raw_files, dict):
        raise ConfigurationError("'files' must be an object")
    if not isinstance(raw_users, dict) or not raw_users:
        raise ConfigurationError("'users' must be a non-empty object")

    # Accept the old misspelled key for compatibility with existing settings.json.
    encrypted_file_value = raw_files.get("encrypted", raw_files.get("incrypted"))

    files = FilePaths(
        source=_resolve_path(raw_files.get("initial"), field_name="files.initial", base_dir=base_dir),
        encrypted=_resolve_path(
            encrypted_file_value, field_name="files.encrypted", base_dir=base_dir
        ),
        decrypted=_resolve_path(
            raw_files.get("decrypted"), field_name="files.decrypted", base_dir=base_dir
        ),
    )

    users: dict[str, UserKeyPaths] = {}
    for username, raw_user in raw_users.items():
        if not isinstance(username, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", username):
            raise ConfigurationError(
                f"Invalid username '{username}'. Use only letters, digits, '_' and '-'."
            )
        if not isinstance(raw_user, dict):
            raise ConfigurationError(f"Configuration for user '{username}' must be an object")

        users[username] = UserKeyPaths(
            public=_resolve_path(
                raw_user.get("public_key"),
                field_name=f"users.{username}.public_key",
                base_dir=base_dir,
            ),
            private=_resolve_path(
                raw_user.get("private_key"),
                field_name=f"users.{username}.private_key",
                base_dir=base_dir,
            ),
        )

    encrypted_keys_dir_value = raw_config.get("encrypted_keys_dir", "encrypted_keys")

    return AppConfig(
        files=files,
        symmetric_key=_resolve_path(
            raw_config.get("symmetric_key"),
            field_name="symmetric_key",
            base_dir=base_dir,
        ),
        encrypted_keys_dir=_resolve_path(
            encrypted_keys_dir_value,
            field_name="encrypted_keys_dir",
            base_dir=base_dir,
        ),
        users=users,
    )

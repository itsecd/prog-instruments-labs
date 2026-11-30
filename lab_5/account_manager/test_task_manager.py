"""Functional and privacy checks for the account manager."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import task_manager as app


class AccountManagerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.original_file = app.users_file
        self.addCleanup(setattr, app, "users_file", self.original_file)
        app.users_file = str(Path(self.tmp.name) / "users.json")
        Path(app.users_file).write_text("[]", encoding="utf-8")

    def test_registration_and_duplicate(self):
        with self.assertLogs(app.logger, level="INFO") as logs:
            self.assertTrue(app.register_user("alice", "pw", "alice@example.org"))
            self.assertFalse(app.register_user("alice", "pw", "alice@example.org"))
        self.assertIn("registration completed", " ".join(logs.output).lower())
        self.assertIn("Registration rejected", " ".join(logs.output))
        self.assertEqual(len(json.loads(Path(app.users_file).read_text())), 1)

    def test_login_success_and_failure(self):
        app.register_user("alice", "pw", "alice@example.org")
        with self.assertLogs(app.logger, level="INFO") as logs:
            self.assertTrue(app.login("alice", "pw"))
            self.assertFalse(app.login("alice", "incorrect"))
        self.assertIn("authentication succeeded", " ".join(logs.output))
        self.assertIn("authentication failed", " ".join(logs.output))

    def test_password_change_and_delete(self):
        app.register_user("alice", "old", "alice@example.org")
        with self.assertLogs(app.logger, level="INFO") as logs:
            self.assertFalse(app.change_password("alice", "wrong", "new"))
            self.assertTrue(app.change_password("alice", "old", "new"))
            self.assertFalse(app.delete_user("alice", "old"))
            self.assertTrue(app.delete_user("alice", "new"))
        self.assertIn("Password change completed", " ".join(logs.output))
        self.assertIn("deletion completed", " ".join(logs.output))
        self.assertEqual(json.loads(Path(app.users_file).read_text()), [])

    def test_user_lookup(self):
        app.register_user("alice", "pw", "alice@example.org")
        with self.assertLogs(app.logger, level="INFO") as logs:
            self.assertEqual(app.get_user_info("alice")["role"], "user")
            self.assertIsNone(app.get_user_info("missing"))
        self.assertIn("request succeeded", " ".join(logs.output))
        self.assertIn("user was not found", " ".join(logs.output))

    def test_missing_file_is_reported_and_raised(self):
        Path(app.users_file).unlink()
        with self.assertLogs(app.logger, level="ERROR") as logs:
            with self.assertRaises(FileNotFoundError):
                app.load_users()
        self.assertIn("User storage could not be read", " ".join(logs.output))

    def test_invalid_json_is_reported_and_raised(self):
        Path(app.users_file).write_text("{invalid", encoding="utf-8")
        with self.assertLogs(app.logger, level="ERROR"):
            with self.assertRaises(json.JSONDecodeError):
                app.load_users()

    def test_secrets_and_personal_data_are_not_logged(self):
        name = "sensitive_username"
        password = "sensitive_password"
        email = "sensitive_email@example.org"
        with self.assertLogs(app.logger, level="DEBUG") as logs:
            app.register_user(name, password, email)
            app.login(name, password)
            app.change_password(name, password, "another_secret")
            app.get_user_info(name)
        text = "\n".join(logs.output)
        for secret in (name, password, email, "another_secret"):
            self.assertNotIn(secret, text)

    def test_console_logging_configuration(self):
        script = Path(app.__file__).resolve()
        result = subprocess.run(
            [sys.executable, str(script)], input="9\n", text=True,
            capture_output=True, cwd=self.tmp.name, check=False,
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("Account manager started", result.stderr)
        self.assertIn("unsupported operation", result.stderr)
        self.assertIn("WARNING", result.stderr)
        self.assertIn("1. Register", result.stdout)


if __name__ == "__main__":
    unittest.main()

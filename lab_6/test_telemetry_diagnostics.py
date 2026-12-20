"""Модульные тесты для TelemetryDiagnostics (pytest)."""

from unittest.mock import Mock

import pytest

import client as client_module
from client import TelemetryClient
from telemetry import TelemetryDiagnostics


class FakeClient:
    """Заглушка TelemetryClient: подключается с попытки succeed_on_attempt.

    Запоминает вызовы, чтобы тест мог их проверить.
    """

    def __init__(self, succeed_on_attempt=None):
        self.succeed_on_attempt = succeed_on_attempt
        self.online_status = False
        self.connect_calls = 0
        self.sent = []

    def disconnect(self):
        self.online_status = False

    def connect(self, connection_string):
        self.connect_calls += 1
        if self.succeed_on_attempt is not None:
            self.online_status = self.connect_calls >= self.succeed_on_attempt

    def send(self, message):
        self.sent.append(message)

    def receive(self):
        return "diagnostic data"


@pytest.fixture
def diagnostics():
    return TelemetryDiagnostics()


@pytest.mark.parametrize("succeed_on_attempt", [1, 2, 3])
def test_check_transmission_retries_until_connected(diagnostics, succeed_on_attempt):
    fake = FakeClient(succeed_on_attempt)
    diagnostics._telemetry_client = fake
    diagnostics.check_transmission()
    assert fake.connect_calls == succeed_on_attempt
    assert fake.sent == [TelemetryClient.DIAGNOSTIC_MESSAGE]
    assert diagnostics.diagnostic_info == "diagnostic data"


@pytest.mark.parametrize("succeed_on_attempt", [None, 4])
def test_check_transmission_fails_after_three_attempts(diagnostics, succeed_on_attempt):
    fake = FakeClient(succeed_on_attempt)
    diagnostics._telemetry_client = fake
    diagnostics.diagnostic_info = "old data"
    with pytest.raises(Exception, match="Unable to connect"):
        diagnostics.check_transmission()
    assert fake.connect_calls == 3
    assert fake.sent == []
    assert diagnostics.diagnostic_info == ""


def test_check_transmission_connects_to_diagnostic_channel(diagnostics):
    fake = FakeClient(succeed_on_attempt=1)
    fake.connect = Mock(side_effect=fake.connect)
    diagnostics._telemetry_client = fake
    diagnostics.check_transmission()
    fake.connect.assert_called_once_with("*111#")


def test_check_transmission_with_real_client_and_stubbed_random(
    diagnostics, monkeypatch
):
    monkeypatch.setattr(client_module.random, "randint", lambda low, high: 1)
    diagnostics.check_transmission()
    assert diagnostics.diagnostic_info.startswith("LAST TX rate")

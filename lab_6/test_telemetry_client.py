"""Модульные тесты для TelemetryClient (pytest)."""

import pytest

import client as client_module
from client import TelemetryClient


@pytest.fixture
def telemetry_client():
    """Новый клиент для каждого теста."""
    return TelemetryClient()


def pick_bound(side):
    """Заглушка random.randint: возвращает нижнюю или верхнюю границу."""

    def fake(low, high):
        return low if side == "low" else high

    return fake


def test_new_client_is_offline(telemetry_client):
    assert telemetry_client.online_status is False


@pytest.mark.parametrize(
    "random_value, expected_online",
    [(1, True), (2, True), (3, False), (10, False)],
)
def test_connect_result_depends_on_random(
    telemetry_client, monkeypatch, random_value, expected_online
):
    # граница успеха: randint <= 2 (20% шанс)
    monkeypatch.setattr(client_module.random, "randint", lambda low, high: random_value)
    telemetry_client.connect("*111#")
    assert telemetry_client.online_status is expected_online


@pytest.mark.parametrize("connection_string", [None, ""])
def test_connect_rejects_empty_connection_string(telemetry_client, connection_string):
    with pytest.raises(Exception):
        telemetry_client.connect(connection_string)
    assert telemetry_client.online_status is False


def test_disconnect_makes_client_offline(telemetry_client, monkeypatch):
    monkeypatch.setattr(client_module.random, "randint", lambda low, high: 1)
    telemetry_client.connect("*111#")
    assert telemetry_client.online_status is True
    telemetry_client.disconnect()
    assert telemetry_client.online_status is False


@pytest.mark.parametrize("message", [None, ""])
def test_send_rejects_empty_message(telemetry_client, message):
    with pytest.raises(Exception):
        telemetry_client.send(message)


def test_receive_returns_diagnostic_info_after_diagnostic_request(telemetry_client):
    telemetry_client.send(TelemetryClient.DIAGNOSTIC_MESSAGE)
    message = telemetry_client.receive()
    assert message.startswith("LAST TX rate")
    assert "PCM/FM" in message
    assert "Remote Rtrn Count" in message


def test_diagnostic_message_is_returned_only_once(telemetry_client, monkeypatch):
    monkeypatch.setattr(client_module.random, "randint", pick_bound("low"))
    telemetry_client.send(TelemetryClient.DIAGNOSTIC_MESSAGE)
    first = telemetry_client.receive()
    second = telemetry_client.receive()
    assert first.startswith("LAST TX rate")
    assert second == "V" * 61


@pytest.mark.parametrize(
    "side, expected_length, expected_char",
    [("low", 61, "V"), ("high", 111, "~")],
)
def test_random_message_length_and_content(
    telemetry_client, monkeypatch, side, expected_length, expected_char
):
    # длина = randint(0, 50) + 60 + 1, символ = chr(randint(0, 40) + 86)
    monkeypatch.setattr(client_module.random, "randint", pick_bound(side))
    telemetry_client.send("ordinary message")
    assert telemetry_client.receive() == expected_char * expected_length

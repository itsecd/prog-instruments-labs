"""Comprehensive pytest unit test suite for Racing-Car-Katas (Lab 6).

Demonstrates fixtures, parametrization, mocks (patch / MagicMock / PropertyMock),
stubs, monkeypatching, and exception assertions across:
- TirePressureMonitoringSystem (Sensor, Alarm)
- TelemetrySystem (TelemetryClient, TelemetryDiagnostics)
- Leaderboard (Driver, SelfDrivingCar, Race, Leaderboard)
"""

from __future__ import annotations

from unittest.mock import MagicMock, PropertyMock, call, patch

import pytest

from lab_6.leaderboard import Driver, Leaderboard, Race, SelfDrivingCar
from lab_6.sensor import Sensor
from lab_6.telemetry_client import TelemetryClient
from lab_6.telemetry_diagnostics import TelemetryDiagnostics
from lab_6.tire_pressure_monitoring import Alarm


class StubSensor:
    """Minimal stub returning a predetermined sequence of PSI readings."""

    def __init__(self, readings: list[float]) -> None:
        self._readings = iter(readings)

    def pop_next_pressure_psi_value(self) -> float:
        return next(self._readings)


@pytest.fixture
def sample_drivers() -> tuple[Driver, Driver, SelfDrivingCar]:
    hamilton = Driver("Lewis Hamilton", "UK")
    verstappen = Driver("Max Verstappen", "NL")
    ai_driver = SelfDrivingCar("1.2", "Acme")
    return hamilton, verstappen, ai_driver


@pytest.fixture
def sample_leaderboard(
    sample_drivers: tuple[Driver, Driver, SelfDrivingCar],
) -> Leaderboard:
    hamilton, verstappen, ai_driver = sample_drivers
    race1 = Race("Australian GP", [hamilton, verstappen, ai_driver])
    race2 = Race("Monaco GP", [ai_driver, hamilton, verstappen])
    race3 = Race("Silverstone GP", [hamilton, ai_driver, verstappen])
    return Leaderboard([race1, race2, race3])


def test_alarm_is_off_by_default() -> None:
    alarm = Alarm()
    assert alarm.is_alarm_on is False


@pytest.mark.parametrize(
    ("pressure", "expected_alarm"),
    [
        (16.9, True),   # just below lower threshold
        (17.0, False),  # lower boundary
        (19.0, False),  # nominal
        (21.0, False),  # upper boundary
        (21.1, True),   # just above upper threshold
    ],
)
def test_alarm_thresholds_with_mocked_sensor(
    pressure: float,
    expected_alarm: bool,
) -> None:
    alarm = Alarm()
    with patch.object(Sensor, "pop_next_pressure_psi_value", return_value=pressure):
        alarm.check()
    assert alarm.is_alarm_on is expected_alarm


def test_alarm_stays_on_after_normal_reading_using_stub() -> None:
    alarm = Alarm()
    with patch(
        "lab_6.tire_pressure_monitoring.Sensor",
        return_value=StubSensor([15.5, 19.0]),
    ):
        sticky_alarm = Alarm()
        sticky_alarm.check()
        assert sticky_alarm.is_alarm_on is True
        sticky_alarm.check()
        assert sticky_alarm.is_alarm_on is True
    assert alarm.is_alarm_on is False


def test_sensor_pressure_reading_with_monkeypatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("random.random", lambda: 0.5)
    sensor = Sensor()
    # offset (16) + 6 * 0.5 * 0.5 = 17.5
    assert sensor.pop_next_pressure_psi_value() == pytest.approx(17.5)


def test_telemetry_diagnostics_happy_path_call_sequence() -> None:
    mock_client = MagicMock(spec=TelemetryClient)
    mock_client.online_status = True
    mock_client.receive.return_value = "DIAG_OK"

    with patch(
        "lab_6.telemetry_diagnostics.TelemetryClient", return_value=mock_client
    ) as mock_cls:
        mock_cls.DIAGNOSTIC_MESSAGE = TelemetryClient.DIAGNOSTIC_MESSAGE
        diagnostics = TelemetryDiagnostics()
        diagnostics.check_transmission()

    assert diagnostics.diagnostic_info == "DIAG_OK"
    assert mock_client.method_calls == [
        call.disconnect(),
        call.send(TelemetryClient.DIAGNOSTIC_MESSAGE),
        call.receive(),
    ]


def test_telemetry_diagnostics_retries_until_connected() -> None:
    mock_client = MagicMock()
    type(mock_client).online_status = PropertyMock(
        side_effect=[False, False, True, True]
    )
    mock_client.receive.return_value = "RECOVERED"

    with patch(
        "lab_6.telemetry_diagnostics.TelemetryClient", return_value=mock_client
    ) as mock_cls:
        mock_cls.DIAGNOSTIC_MESSAGE = TelemetryClient.DIAGNOSTIC_MESSAGE
        diagnostics = TelemetryDiagnostics()
        diagnostics.check_transmission()

    assert diagnostics.diagnostic_info == "RECOVERED"
    assert mock_client.connect.call_args_list == [
        call(TelemetryDiagnostics.DiagnosticChannelConnectionString),
        call(TelemetryDiagnostics.DiagnosticChannelConnectionString),
    ]


def test_telemetry_diagnostics_raises_after_three_failed_retries() -> None:
    mock_client = MagicMock()
    type(mock_client).online_status = PropertyMock(return_value=False)

    with patch("lab_6.telemetry_diagnostics.TelemetryClient", return_value=mock_client):
        diagnostics = TelemetryDiagnostics()
        with pytest.raises(Exception, match=r"Unable to connect\."):
            diagnostics.check_transmission()

    assert mock_client.connect.call_count == 3
    mock_client.send.assert_not_called()


def test_telemetry_client_connect_disconnect_and_diagnostic_receive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("random.randint", lambda a, b: 2)
    client = TelemetryClient()
    assert client.online_status is False

    client.connect("*111#")
    assert client.online_status is True

    client.send(TelemetryClient.DIAGNOSTIC_MESSAGE)
    diag = client.receive()
    assert "LAST TX rate" in diag

    # Second receive falls back to random response because flag was reset.
    client.send("PING")
    random_reply = client.receive()
    assert len(random_reply) >= 60

    client.disconnect()
    assert client.online_status is False


@pytest.mark.parametrize("bad_input", [None, ""])
def test_telemetry_client_rejects_empty_connection_and_message(
    bad_input: str | None,
) -> None:
    client = TelemetryClient()
    with pytest.raises(Exception):  # noqa: B017
        client.connect(bad_input)
    with pytest.raises(Exception):  # noqa: B017
        client.send(bad_input)


def test_leaderboard_driver_points(sample_leaderboard: Leaderboard) -> None:
    points = sample_leaderboard.driver_points()
    assert points["Lewis Hamilton"] == 25 + 18 + 25
    assert points["Self Driving Car - Acme (1.2)"] == 15 + 25 + 18
    assert points["Max Verstappen"] == 18 + 15 + 15


def test_leaderboard_driver_rankings(sample_leaderboard: Leaderboard) -> None:
    assert sample_leaderboard.driver_rankings() == [
        "Lewis Hamilton",
        "Self Driving Car - Acme (1.2)",
        "Max Verstappen",
    ]


@pytest.mark.parametrize(
    ("position_index", "expected_points"),
    [(0, 25), (1, 18), (2, 15)],
)
def test_race_points_by_finishing_position(
    sample_drivers: tuple[Driver, Driver, SelfDrivingCar],
    position_index: int,
    expected_points: int,
) -> None:
    race = Race("Monza GP", list(sample_drivers))
    assert race.points(sample_drivers[position_index]) == expected_points


def test_race_driver_name_formats_self_driving_car(
    sample_drivers: tuple[Driver, Driver, SelfDrivingCar],
) -> None:
    hamilton, _, ai_driver = sample_drivers
    race = Race("Spa GP", [hamilton, ai_driver])
    assert race.driver_name(hamilton) == "Lewis Hamilton"
    assert race.driver_name(ai_driver) == "Self Driving Car - Acme (1.2)"


def test_leaderboard_empty_races_returns_empty_results() -> None:
    board = Leaderboard([])
    assert dict(board.driver_points()) == {}
    assert board.driver_rankings() == []

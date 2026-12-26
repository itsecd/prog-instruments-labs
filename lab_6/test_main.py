import csv
import runpy
import sys
from collections import Counter
from unittest import mock

import pytest

import main as main_module
from main import EVENT_RE, VALID_EVENTS, parse_logs


def make_line(message):
    """Создаёт строку SSH-лога с корректным syslog-префиксом."""
    return f"Jan  1 12:00:00 server sshd[123]: {message}"


def run_parser(tmp_path, lines, threshold=5):
    """Запускает parse_logs и возвращает содержимое CSV как список строк."""
    input_file = tmp_path / "auth.log"
    output_file = tmp_path / "report.csv"
    input_file.write_text("\n".join(lines), encoding="utf-8")

    parse_logs(str(input_file), str(output_file), threshold=threshold)

    with output_file.open(newline="", encoding="utf-8") as file:
        return list(csv.reader(file))


@pytest.mark.parametrize(
    "message,expected_event",
    [
        ("Accepted password for alice from 192.0.2.1 port 22 ssh2", "accepted"),
        ("Failed password for alice from 192.0.2.1 port 22 ssh2", "failed"),
        ("Invalid user for invalid user admin from 192.0.2.1 port 22", "invalid_user"),
        ("Connection closed by authenticating user root 192.0.2.1 port 22", "conn_closed"),
        ("Disconnected from 192.0.2.1 port 22 for alice", "disconnected"),
        ("Received disconnect from 192.0.2.1 port 22 for alice", "received_disconnect"),
        (
            "error: maximum authentication attempts exceeded for root "
            "from 192.0.2.1 port 22 ssh2",
            "max_attempts",
        ),
    ],
)
def test_event_re_recognizes_all_supported_events(message, expected_event):
    """Каждое поддерживаемое сообщение переводится в нужный тип события."""
    match = EVENT_RE.match(message)

    assert match is not None
    assert VALID_EVENTS[match.group("event")] == expected_event


@pytest.mark.parametrize(
    "line",
    [
        "\n",
        "not a syslog line",
        make_line("Unknown event for alice from 192.0.2.1 port 22"),
        make_line("Failed password from 192.0.2.1 port 22 ssh2"),
        make_line("Failed password for alice from 999.999.999.999 port 22 ssh2"),
        make_line("Failed password for alice from 192.0.2.1 ssh2"),
        make_line("Failed password for alice from 192.0.2.1 port 0 ssh2"),
        make_line("Failed password for alice from 192.0.2.1 port 65536 ssh2"),
    ],
)
def test_parse_logs_ignores_empty_malformed_and_incomplete_lines(tmp_path, line):
    """Некорректные строки не попадают в отчёт даже при пороге 1."""
    assert run_parser(tmp_path, [line], threshold=1) == [["analysis"]]


def test_parse_logs_reports_service_login_attempts(tmp_path):
    """Сервисные логины выводятся с количеством попыток, обычные — нет."""
    lines = [
        make_line("Invalid user for invalid user admin from 203.0.113.5 port 22"),
        make_line("Invalid user for invalid user admin from 203.0.113.5 port 22"),
        make_line("Invalid user for invalid user alice from 203.0.113.5 port 22"),
    ]

    rows = run_parser(tmp_path, lines, threshold=99)

    assert rows == [
        ["analysis"],
        ["admin: 2 attempts (service login)"],
    ]


def test_parse_logs_detects_enumeration_and_sorts_usernames(tmp_path):
    """Перебор логинов определяется по уникальным именам, имена сортируются."""
    lines = [
        make_line(f"Invalid user for invalid user {user} from 203.0.113.7 port 22")
        for user in ("zeta", "alpha", "beta")
    ]

    rows = run_parser(tmp_path, lines, threshold=3)

    assert rows == [
        ["analysis"],
        ["203.0.113.7: 3 logins (alpha, beta, zeta)"],
        ["203.0.113.7: 3 failed attempts"],
    ]


def test_parse_logs_does_not_report_values_below_threshold(tmp_path):
    """Если порог не достигнут, подозрительная активность не выводится."""
    lines = [
        make_line(f"Invalid user for invalid user {user} from 203.0.113.8 port 22")
        for user in ("alpha", "beta")
    ]

    assert run_parser(tmp_path, lines, threshold=3) == [["analysis"]]


def test_parse_logs_combines_failed_and_invalid_user_attempts(tmp_path):
    """Failed и Invalid user участвуют в общем счётчике неудачных попыток."""
    lines = [
        make_line("Failed password for alice from 198.51.100.10 port 22 ssh2"),
        make_line("Invalid user for invalid user admin from 198.51.100.10 port 22"),
    ]

    rows = run_parser(tmp_path, lines, threshold=2)

    assert rows == [
        ["analysis"],
        ["admin: 1 attempts (service login)"],
        ["198.51.100.10: 2 failed attempts"],
    ]


def test_parse_logs_validates_accepted_authentication_data(tmp_path, monkeypatch):
    """Accepted учитывается только с методом и fingerprint для publickey."""
    counters = []

    def counter_factory(*args, **kwargs):
        counter = Counter(*args, **kwargs)
        counters.append(counter)
        return counter

    monkeypatch.setattr(main_module, "Counter", counter_factory)

    valid_fingerprint = "A" * 43
    lines = [
        make_line("Accepted for alice from 192.0.2.20 port 22 ssh2"),
        make_line("Accepted publickey for alice from 192.0.2.20 port 22 ssh2"),
        make_line(
            "Accepted publickey for alice from 192.0.2.20 port 22 ssh2 "
            f"RSA SHA256:{valid_fingerprint}"
        ),
        make_line("Accepted password for bob from 192.0.2.20 port 22 ssh2"),
    ]

    assert run_parser(tmp_path, lines) == [["analysis"]]
    assert counters[0] == Counter({"accepted": 2})


def test_parse_logs_raises_on_missing_input_file(tmp_path):
    """Отсутствие входного файла не скрывается от вызывающего кода."""
    with pytest.raises(FileNotFoundError):
        parse_logs(
            str(tmp_path / "missing.log"),
            str(tmp_path / "report.csv"),
        )


def test_main_forwards_custom_cli_arguments():
    """main передаёт в parse_logs аргументы, заданные через CLI."""
    argv = ["main.py", "auth.log", "-o", "custom.csv", "-t", "3"]

    with mock.patch.object(sys, "argv", argv), \
            mock.patch.object(main_module, "parse_logs") as parse_mock:
        main_module.main()

    parse_mock.assert_called_once_with("auth.log", "custom.csv", 3)


def test_main_uses_default_cli_arguments():
    """Без необязательных аргументов используются стандартные значения."""
    with mock.patch.object(sys, "argv", ["main.py", "auth.log"]), \
            mock.patch.object(main_module, "parse_logs") as parse_mock:
        main_module.main()

    parse_mock.assert_called_once_with("auth.log", "ssh_events.csv", 5)


def test_main_without_input_file_exits_with_code_2():
    """Без обязательного входного файла argparse завершает работу с кодом 2."""
    with mock.patch.object(sys, "argv", ["main.py"]):
        with pytest.raises(SystemExit) as exc_info:
            main_module.main()

    assert exc_info.value.code == 2


def test_module_entry_point_runs_main(tmp_path):
    """Запуск файла как скрипта вызывает main и создаёт CSV-отчёт."""
    input_file = tmp_path / "auth.log"
    output_file = tmp_path / "report.csv"
    input_file.write_text("", encoding="utf-8")
    argv = ["main.py", str(input_file), "-o", str(output_file)]

    with mock.patch.object(sys, "argv", argv):
        runpy.run_path(main_module.__file__, run_name="__main__")

    assert output_file.read_text(encoding="utf-8").splitlines() == ["analysis"]

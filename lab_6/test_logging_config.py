"""Unit tests for logging_config."""

import logging
from pathlib import Path
from unittest import mock

import pytest

import logging_config
from config import APP_NAME


def make_record(created: float = 0.0, msecs: float = 0.0) -> logging.LogRecord:
    record = logging.LogRecord("name", logging.INFO, __file__, 1, "msg", None, None)
    record.created = created
    record.msecs = msecs
    return record


@pytest.mark.parametrize(
    ("created", "msecs", "expected"),
    [
        (0.0, 0.0, "1970-01-01T00:00:00.000Z"),
        (1_700_000_000.0, 123.0, "2023-11-14T22:13:20.123Z"),
        (1_700_000_000.0, 7.0, "2023-11-14T22:13:20.007Z"),
        (86_399.0, 999.0, "1970-01-01T23:59:59.999Z"),
    ],
)
def test_utc_formatter_time(created: float, msecs: float, expected: str) -> None:
    formatter = logging_config.UtcFormatter(logging_config.LOG_FORMAT)
    assert formatter.formatTime(make_record(created, msecs)) == expected


def test_context_filter_adds_app_and_host() -> None:
    with mock.patch("logging_config.socket.gethostname", return_value="lab-pc"):
        context = logging_config.ContextFilter()
    record = make_record()

    assert context.filter(record) is True
    assert record.app == APP_NAME  # type: ignore[attr-defined]
    assert record.host == "lab-pc"  # type: ignore[attr-defined]


def test_get_logger_is_inside_application_namespace() -> None:
    logger = logging_config.get_logger("module")
    assert logger.name == f"{APP_NAME}.module"
    assert logger.parent is logging.getLogger(APP_NAME)


def test_log_event_serialises_fields_sorted(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging_config.get_logger("test")
    with caplog.at_level(logging.DEBUG, logger=APP_NAME):
        logging_config.log_event(logger, logging.INFO, "EVENT", b=2, a="текст")
    assert [r.getMessage() for r in caplog.records] == ['EVENT\t{"a": "текст", "b": 2}']


def test_log_event_converts_unknown_types_to_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    logger = logging_config.get_logger("test")
    with caplog.at_level(logging.DEBUG, logger=APP_NAME):
        logging_config.log_event(logger, logging.INFO, "EVENT", path=Path("a/b"))
    assert caplog.records[0].getMessage() == f'EVENT\t{{"path": "{Path("a/b")}"}}'


def test_log_event_uses_requested_level(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging_config.get_logger("test")
    with caplog.at_level(logging.DEBUG, logger=APP_NAME):
        logging_config.log_event(logger, logging.ERROR, "BAD")
    assert caplog.records[0].levelno == logging.ERROR
    assert caplog.records[0].getMessage() == "BAD\t{}"


def test_setup_logging_creates_file_and_console_handlers(tmp_path: Path) -> None:
    logger = logging_config.setup_logging(log_file=tmp_path / "logs" / "a.log")

    kinds = {type(handler) for handler in logger.handlers}
    assert logging.StreamHandler in kinds
    assert logging.handlers.RotatingFileHandler in kinds
    assert (tmp_path / "logs" / "a.log").exists()
    assert logger.level == logging.DEBUG


def test_setup_logging_is_idempotent(tmp_path: Path) -> None:
    for _ in range(3):
        logger = logging_config.setup_logging(log_file=tmp_path / "a.log")
    assert len(logger.handlers) == 2


def test_file_gets_debug_records_but_console_does_not(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_file = tmp_path / "a.log"
    logger = logging_config.setup_logging(log_file=log_file)
    logging_config.log_event(logger, logging.DEBUG, "ONLY_FILE")
    logging_config.log_event(logger, logging.INFO, "BOTH")
    for handler in logger.handlers:
        handler.flush()

    content = log_file.read_text(encoding="utf-8")
    assert "ONLY_FILE" in content
    assert "BOTH" in content
    assert "ONLY_FILE" not in capsys.readouterr().err


def test_console_level_can_be_changed(capsys: pytest.CaptureFixture[str]) -> None:
    logger = logging_config.setup_logging(console_level=logging.ERROR, log_file=None)
    logging_config.log_event(logger, logging.WARNING, "QUIET")
    logging_config.log_event(logger, logging.ERROR, "LOUD")
    err = capsys.readouterr().err
    assert "QUIET" not in err
    assert "LOUD" in err


def test_record_line_has_seven_tab_separated_fields(tmp_path: Path) -> None:
    log_file = tmp_path / "a.log"
    logger = logging_config.setup_logging(log_file=log_file)
    logging_config.log_event(logger, logging.INFO, "EVENT", x=1)
    for handler in logger.handlers:
        handler.flush()

    fields = log_file.read_text(encoding="utf-8").splitlines()[0].split("\t")
    assert len(fields) == 7
    assert fields[1] == "INFO"
    assert fields[2] == APP_NAME
    assert fields[5] == "EVENT"
    assert fields[6] == '{"x": 1}'


def test_unavailable_log_file_falls_back_to_console(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")

    logger = logging_config.setup_logging(log_file=blocker / "a.log")

    assert len(logger.handlers) == 1
    assert "LOG_FILE_UNAVAILABLE" in capsys.readouterr().err


def test_setup_without_file_uses_only_console() -> None:
    logger = logging_config.setup_logging(log_file=None)
    assert len(logger.handlers) == 1

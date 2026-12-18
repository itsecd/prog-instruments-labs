"""Unit tests for Expense Tracker."""

import argparse
import csv
import runpy
import sys
from datetime import date
from unittest.mock import Mock

import pytest

import expense_tracker as tracker


@pytest.fixture
def data_file(tmp_path, monkeypatch):
    """Isolate CSV storage from real user data."""
    path = tmp_path / "expenses.csv"
    monkeypatch.setattr(tracker, "DATA_FILE", path)
    return path


@pytest.fixture
def expenses():
    """Provide sample expenses for testing."""
    return [
        tracker.Expense("2025-01-01", 12.5, "Food", "Lunch"),
        tracker.Expense("2025-02-01", 20.0, "Rent"),
        tracker.Expense("2025-01-02", 2.5, "Food"),
    ]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2025-01-01", date(2025, 1, 1)),
        ("2024-02-29", date(2024, 2, 29)),
        ("2025-12-31", date(2025, 12, 31)),
    ],
)
def test_parse_valid_date(value, expected):
    assert tracker.parse_expense_date(value) == expected


def test_parse_default_date(monkeypatch):
    fixed_date = date(2025, 6, 15)
    date_mock = Mock()
    date_mock.today.return_value = fixed_date

    monkeypatch.setattr(tracker, "date", date_mock)

    assert tracker.parse_expense_date(None) == fixed_date
    date_mock.today.assert_called_once_with()


@pytest.mark.parametrize(
    "value",
    [
        "2025-02-30",
        "2025-13-01",
        "invalid",
        "01/01/2025",
    ],
)
def test_parse_invalid_date(value):
    with pytest.raises(SystemExit, match="Invalid --date"):
        tracker.parse_expense_date(value)


@pytest.mark.parametrize("note", [" Lunch ", None, ""])
def test_expense_from_args(note):
    args = argparse.Namespace(
        date="2025-01-01",
        amount=12.5,
        category=" Food ",
        note=note,
    )

    expense = tracker.Expense.from_args(args)

    assert expense == tracker.Expense(
        "2025-01-01",
        12.5,
        "Food",
        (note or "").strip(),
    )


@pytest.mark.parametrize("amount", [0, -1, -100.5])
def test_expense_rejects_invalid_amount(amount):
    args = argparse.Namespace(
        date="2025-01-01",
        amount=amount,
        category="Food",
        note=None,
    )

    with pytest.raises(SystemExit, match="must be positive"):
        tracker.Expense.from_args(args)


def test_create_csv_file(data_file):
    tracker.ensure_file_exists()

    assert data_file.is_file()

    with data_file.open(encoding="utf-8") as file:
        assert file.read().strip() == "date,amount,category,note"


def test_preserve_existing_csv(data_file):
    content = "date,amount,category,note\n2025-01-01,10,Food,\n"
    data_file.write_text(content, encoding="utf-8")

    tracker.ensure_file_exists()

    assert data_file.read_text(encoding="utf-8") == content


@pytest.mark.parametrize(
    ("note", "expected"),
    [("Lunch", "Lunch"), ("", ""), (None, "")],
)
def test_expense_from_valid_row(note, expected):
    row = {
        "date": "2025-01-01",
        "amount": "12.5",
        "category": "Food",
        "note": note,
    }

    assert tracker._expense_from_row(row) == tracker.Expense(
        "2025-01-01", 12.5, "Food", expected
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("date", ""),
        ("amount", ""),
        ("amount", "invalid"),
        ("category", ""),
    ],
)
def test_expense_from_invalid_row(field, value):
    row = {
        "date": "2025-01-01",
        "amount": "12.5",
        "category": "Food",
    }
    row[field] = value

    assert tracker._expense_from_row(row) is None


def test_write_expenses(data_file, expenses):
    for expense in expenses:
        tracker.write_expense(expense)

    with data_file.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 3
    assert rows[0]["category"] == "Food"
    assert float(rows[0]["amount"]) == pytest.approx(12.5)
    assert rows[0]["note"] == "Lunch"


def test_read_empty_csv(data_file):
    assert tracker.read_expenses() == []
    assert data_file.exists()


def test_read_skips_invalid_rows(data_file):
    data_file.write_text(
        "date,amount,category,note\n"
        "2025-01-01,12.5,Food,Lunch\n"
        "2025-01-02,invalid,Food,\n"
        ",10,Food,\n",
        encoding="utf-8",
    )

    assert tracker.read_expenses() == [
        tracker.Expense("2025-01-01", 12.5, "Food", "Lunch")
    ]


def test_write_read_round_trip(data_file, expenses):
    for expense in expenses:
        tracker.write_expense(expense)

    assert tracker.read_expenses() == expenses


def test_summarize_by_category(expenses):
    result = tracker.summarize_by_category(expenses)

    assert result == {"Food": 15.0, "Rent": 20.0}
    assert list(result) == ["Food", "Rent"]


def test_summarize_by_month(expenses):
    result = tracker.summarize_by_month(expenses)

    assert result == {"2025-01": 15.0, "2025-02": 20.0}
    assert list(result) == ["2025-01", "2025-02"]


def test_summarize_unknown_month():
    expense = tracker.Expense("invalid", 5.0, "Food")

    assert tracker.summarize_by_month([expense]) == {
        "unknown": 5.0
    }


def test_cmd_add(monkeypatch, capsys):
    write_mock = Mock()
    monkeypatch.setattr(tracker, "write_expense", write_mock)

    args = argparse.Namespace(
        date="2025-01-01",
        amount=12.5,
        category="Food",
        note="Lunch",
    )

    tracker.cmd_add(args)

    write_mock.assert_called_once_with(
        tracker.Expense("2025-01-01", 12.5, "Food", "Lunch")
    )

    output = capsys.readouterr().out
    assert "Added:" in output
    assert "$12.50" in output
    assert "Lunch" in output


def test_cmd_list_empty(monkeypatch, capsys):
    read_mock = Mock(return_value=[])
    monkeypatch.setattr(tracker, "read_expenses", read_mock)

    tracker.cmd_list(argparse.Namespace())

    read_mock.assert_called_once_with()
    assert "No expenses yet" in capsys.readouterr().out


def test_cmd_list_with_expenses(monkeypatch, capsys, expenses):
    read_mock = Mock(return_value=expenses)
    monkeypatch.setattr(tracker, "read_expenses", read_mock)

    tracker.cmd_list(argparse.Namespace())

    output = capsys.readouterr().out

    assert "DATE" in output
    assert "AMOUNT" in output
    assert "Food" in output
    assert "Lunch" in output
    assert "20.00" in output
    read_mock.assert_called_once_with()


def test_cmd_summary_empty(monkeypatch, capsys):
    monkeypatch.setattr(
        tracker, "read_expenses", Mock(return_value=[])
    )

    tracker.cmd_summary(argparse.Namespace(by="category"))

    assert "No expenses yet" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("group", "expected"),
    [
        ("category", "Summary by category"),
        ("month", "Summary by month"),
    ],
)
def test_cmd_summary(monkeypatch, capsys, expenses, group, expected):
    read_mock = Mock(return_value=expenses)
    monkeypatch.setattr(tracker, "read_expenses", read_mock)

    tracker.cmd_summary(argparse.Namespace(by=group))

    output = capsys.readouterr().out

    assert expected in output
    assert "TOTAL" in output
    assert "35.00" in output
    read_mock.assert_called_once_with()


@pytest.mark.parametrize(
    ("arguments", "handler"),
    [
        (
            ["add", "--amount", "10", "--category", "Food"],
            tracker.cmd_add,
        ),
        (["list"], tracker.cmd_list),
        (["summary", "--by", "month"], tracker.cmd_summary),
    ],
)
def test_parser_dispatch(arguments, handler):
    args = tracker.build_parser().parse_args(arguments)

    assert args.func is handler


def test_main_dispatch(monkeypatch):
    handler = Mock()

    monkeypatch.setattr(tracker, "cmd_list", handler)
    monkeypatch.setattr(
        sys, "argv", ["expense_tracker.py", "list"]
    )

    tracker.main()

    handler.assert_called_once()
    args = handler.call_args.args[0]
    assert args.command == "list"


def test_script_entrypoint(monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["expense_tracker.py", "--help"]
    )

    with pytest.raises(SystemExit) as error:
        runpy.run_path(
            tracker.__file__,
            run_name="__main__",
        )

    assert error.value.code == 0
    assert "Expense Tracker CLI" in capsys.readouterr().out

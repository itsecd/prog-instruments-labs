"""Regression tests for optimized CSV processing."""

import argparse
import csv

import pytest

import expense_tracker as tracker


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows(rows)


@pytest.mark.parametrize(
    "rows",
    [
        [
            ("date", "amount", "category", "note"),
            ("2025-01-01", "12.5", "Food", "Lunch"),
            ("2025-02-01", "20", "Rent"),
            ("2025-03-01", "invalid", "Food", ""),
            ("2025-03-02", "10", "", ""),
            ("short",),
            (),
        ],
        [
            ("category", "note", "amount", "date"),
            ("Food", "Lunch", "12.5", "2025-01-01"),
            ("Rent", "", "20", "2025-02-01"),
            ("Food", "", "invalid", "2025-03-01"),
            ("", "", "10", "2025-03-02"),
        ],
    ],
)
def test_csv_header_compatibility(tmp_path, monkeypatch, rows):
    path = tmp_path / "expenses.csv"
    monkeypatch.setattr(tracker, "DATA_FILE", path)
    write_csv(path, rows)

    expected = [
        tracker.Expense("2025-01-01", 12.5, "Food", "Lunch"),
        tracker.Expense("2025-02-01", 20.0, "Rent", ""),
    ]

    assert list(tracker.iter_expenses()) == expected
    assert tracker.read_expenses() == expected
    assert isinstance(tracker.read_expenses(), list)


def test_lazy_csv_reading(tmp_path, monkeypatch):
    path = tmp_path / "expenses.csv"
    monkeypatch.setattr(tracker, "DATA_FILE", path)

    write_csv(
        path,
        [
            tracker.CSV_FIELDS,
            ("2025-01-01", "10", "Food", ""),
            ("2025-02-01", "20", "Rent", ""),
        ],
    )

    calls = []
    original = tracker._expense_from_values

    def counted(*values):
        calls.append(values)
        return original(*values)

    monkeypatch.setattr(
        tracker, "_expense_from_values", counted
    )

    iterator = tracker.iter_expenses()

    try:
        assert len(calls) == 0
        assert next(iterator).amount == 10.0
        assert len(calls) == 1
        assert next(iterator).amount == 20.0
        assert len(calls) == 2

        with pytest.raises(StopIteration):
            next(iterator)
    finally:
        iterator.close()


@pytest.mark.parametrize("group", ["category", "month"])
def test_streaming_summary(
    tmp_path, monkeypatch, capsys, group
):
    path = tmp_path / "expenses.csv"
    monkeypatch.setattr(tracker, "DATA_FILE", path)

    write_csv(
        path,
        [
            tracker.CSV_FIELDS,
            ("2025-01-01", "12.5", "Food", ""),
            ("2025-01-02", "2.5", "Food", ""),
            ("2025-02-01", "20", "Rent", ""),
        ],
    )

    def forbid_full_read():
        pytest.fail("Summary must not load all expenses")

    monkeypatch.setattr(
        tracker, "read_expenses", forbid_full_read
    )

    tracker.cmd_summary(argparse.Namespace(by=group))
    output = capsys.readouterr().out

    if group == "category":
        assert "Food" in output
        assert "Rent" in output
    else:
        assert "2025-01" in output
        assert "2025-02" in output

    assert "$     15.00" in output
    assert "$     20.00" in output
    assert "$     35.00" in output


@pytest.mark.parametrize("group", ["category", "month"])
def test_summary_with_invalid_rows(
    tmp_path, monkeypatch, capsys, group
):
    path = tmp_path / "expenses.csv"
    monkeypatch.setattr(tracker, "DATA_FILE", path)

    write_csv(
        path,
        [
            tracker.CSV_FIELDS,
            ("2025-01-01", "invalid", "Food", ""),
            ("2025-02-01", "20", "", ""),
        ],
    )

    tracker.cmd_summary(argparse.Namespace(by=group))

    assert capsys.readouterr().out == (
        "No expenses yet. Use 'add' to create one.\n"
    )

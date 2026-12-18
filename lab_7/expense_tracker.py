#!/usr/bin/env python3
"""
Expense Tracker (CLI)
---------------------
A tiny, dependency-free CLI to log and summarize expenses.
Stores data in a CSV file: date,amount,category,note

Examples:
    python expense_tracker.py add --amount 12.5 --category Food --note "Lunch"
    python expense_tracker.py list
    python expense_tracker.py summary --by category
    python expense_tracker.py summary --by month
"""
from __future__ import annotations
import argparse
import csv
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Iterator, Dict, List, Optional
from datetime import date, datetime
from collections import defaultdict

DATA_FILE = Path(__file__).with_name("expenses.csv")
CSV_FIELDS = ("date", "amount", "category", "note")
def parse_expense_date(value: str | None) -> date:
    """Parse expense date or use today's date."""
    if not value:
        return date.today()

    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as error:
        raise SystemExit(
            f"Invalid --date format (use YYYY-MM-DD): {error}"
        )
@dataclass
class Expense:
    date: str  # ISO format YYYY-MM-DD
    amount: float
    category: str
    note: str = ""

    @staticmethod
    def from_args(args: argparse.Namespace) -> "Expense":
        # Parse/validate date
        d = parse_expense_date(args.date)
        if args.amount <= 0:
            raise SystemExit("--amount must be positive.")
        return Expense(
            date=d.isoformat(),
            amount=float(args.amount),
            category=args.category.strip(),
            note=(args.note or "").strip(),
        )

def ensure_file_exists() -> None:
    if not DATA_FILE.exists():
        with DATA_FILE.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()

def _expense_from_values(
    expense_date: Optional[str],
    amount: Optional[str],
    category: Optional[str],
    note: Optional[str],
) -> Optional[Expense]:
    if not expense_date or not amount or not category:
        return None

    try:
        amount_value = float(amount)
    except (TypeError, ValueError):
        return None

    return Expense(
        date=expense_date,
        amount=amount_value,
        category=category,
        note=note or "",
    )


def _expense_from_row(row: Dict[str, str]) -> Optional[Expense]:
    return _expense_from_values(
        row.get("date"),
        row.get("amount"),
        row.get("category"),
        row.get("note"),
    )


def iter_expenses() -> Iterator[Expense]:
    """Read valid expenses without loading the entire CSV."""
    ensure_file_exists()

    with DATA_FILE.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)

        if header == list(CSV_FIELDS):
            for row in reader:
                if len(row) < 3:
                    continue

                expense = _expense_from_values(
                    row[0],
                    row[1],
                    row[2],
                    row[3] if len(row) > 3 else None,
                )

                if expense is not None:
                    yield expense
        else:
            f.seek(0)

            for record in csv.DictReader(f):
                expense = _expense_from_row(record)

                if expense is not None:
                    yield expense


def read_expenses() -> List[Expense]:
    """Return all expenses as a list for existing callers."""
    return list(iter_expenses())


def write_expense(expense: Expense) -> None:
    ensure_file_exists()
    with DATA_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writerow(asdict(expense))

def cmd_add(args: argparse.Namespace) -> None:
    exp = Expense.from_args(args)
    write_expense(exp)
    print(f"Added: {exp.date}  ${exp.amount:.2f}  {exp.category}  {exp.note}")

def cmd_list(args: argparse.Namespace) -> None:
    items = read_expenses()
    if not items:
        print("No expenses yet. Use 'add' to create one.")
        return
    print(f"{'DATE':<12} {'AMOUNT':>10}  {'CATEGORY':<15}  NOTE")
    print("-" * 60)
    for e in items:
        print(f"{e.date:<12} {e.amount:>10.2f}  {e.category:<15}  {e.note}")

def summarize_by_category(items: Iterable[Expense]) -> Dict[str, float]:
    totals: Dict[str, float] = defaultdict(float)
    for e in items:
        totals[e.category] += e.amount
    return dict(sorted(totals.items(), key=lambda kv: kv[0].lower()))

def summarize_by_month(items: Iterable[Expense]) -> Dict[str, float]:
    totals: Dict[str, float] = defaultdict(float)
    for e in items:
        try:
            y, m, _ = e.date.split("-")
            key = f"{y}-{m}"
        except Exception:
            key = "unknown"
        totals[key] += e.amount
    # Sort by YYYY-MM
    return dict(sorted(totals.items(), key=lambda kv: kv[0]))

def cmd_summary(args: argparse.Namespace) -> None:
    items = iter_expenses()

    if args.by == "category":
        totals = summarize_by_category(items)
        heading = "Summary by category"
    else:
        totals = summarize_by_month(items)
        heading = "Summary by month (YYYY-MM)"

    if not totals:
        print("No expenses yet. Use 'add' to create one.")
        return

    print(heading)

    print("-" * 40)
    grand = 0.0
    for k, v in totals.items():
        print(f"{k:<15} ${v:>10.2f}")
        grand += v
    print("-" * 40)
    print(f"{'TOTAL':<15} ${grand:>10.2f}")

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Expense Tracker CLI")
    sub = p.add_subparsers(dest="command", required=True)

    p_add = sub.add_parser("add", help="Add a new expense")
    p_add.add_argument("--amount", type=float, required=True, help="Amount spent")
    p_add.add_argument("--category", type=str, required=True, help="Category (e.g., Food, Rent)")
    p_add.add_argument("--note", type=str, help="Optional note")
    p_add.add_argument("--date", type=str, help="YYYY-MM-DD (defaults to today)")
    p_add.set_defaults(func=cmd_add)

    p_list = sub.add_parser("list", help="List all expenses")
    p_list.set_defaults(func=cmd_list)

    p_sum = sub.add_parser("summary", help="Summarize expenses")
    p_sum.add_argument("--by", choices=["category", "month"], default="category")
    p_sum.set_defaults(func=cmd_summary)

    return p

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()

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
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Dict, List, Optional
from datetime import date, datetime
from collections import defaultdict

from logging_config import setup_logging

DATA_FILE = Path(__file__).with_name("expenses.csv")
CSV_FIELDS = ("date", "amount", "category", "note")
LOGGER = logging.getLogger("expense_tracker")
def parse_expense_date(value: str | None) -> date:
    """Parse expense date or use today's date."""
    if not value:
        return date.today()

    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as error:
        LOGGER.warning("Invalid expense date rejected")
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
            LOGGER.warning("Non-positive expense amount rejected")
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
        LOGGER.info("Expense CSV file created")

def _expense_from_row(row: Dict[str, str]) -> Optional[Expense]:
    expense_date = row.get("date")
    amount = row.get("amount")
    category = row.get("category")

    if not expense_date or not amount or not category:
        LOGGER.warning("CSV row skipped: missing required fields")
        return None

    try:
        amount_value = float(amount)
    except (TypeError, ValueError):
        LOGGER.warning("CSV row skipped: invalid amount")
        return None

    return Expense(
        date=expense_date,
        amount=amount_value,
        category=category,
        note=row.get("note") or "",
    )

def read_expenses() -> List[Expense]:
    LOGGER.debug("Starting CSV read")
    ensure_file_exists()
    items: List[Expense] = []

    with DATA_FILE.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            expense = _expense_from_row(row)
            if expense is not None:
                items.append(expense)

    LOGGER.info("Loaded %d expense records", len(items))
    return items

def write_expense(expense: Expense) -> None:
    ensure_file_exists()
    with DATA_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writerow(asdict(expense))
    LOGGER.info("Expense record saved")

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
    LOGGER.info("Displayed %d expense records", len(items))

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
    items = read_expenses()
    if not items:
        print("No expenses yet. Use 'add' to create one.")
        return
    if args.by == "category":
        totals = summarize_by_category(items)
        print("Summary by category")
    else:
        totals = summarize_by_month(items)
        print("Summary by month (YYYY-MM)")
    print("-" * 40)
    grand = 0.0
    for k, v in totals.items():
        print(f"{k:<15} ${v:>10.2f}")
        grand += v
    print("-" * 40)
    print(f"{'TOTAL':<15} ${grand:>10.2f}")
    LOGGER.info("Generated summary by %s", args.by)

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
    setup_logging()
    parser = build_parser()
    args = parser.parse_args()
    LOGGER.info("Starting command: %s", args.command)
    try:
        args.func(args)
    except OSError:
        LOGGER.exception("File operation failed")
        raise
    LOGGER.info("Completed command: %s", args.command)

if __name__ == "__main__":
    main()

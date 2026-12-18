#!/usr/bin/env python3
"""
Expense Tracker (CLI)
---------------------
A tiny CLI to log and summarize expenses.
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
from typing import Iterable, Dict, List, Optional
from datetime import date, datetime
from collections import defaultdict

from omegaconf.errors import OmegaConfBaseException

from settings import GROUPS, PROFILES, load_settings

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

def ensure_file_exists(data_file: Path) -> None:
    if not data_file.exists():
        data_file.parent.mkdir(parents=True, exist_ok=True)
        with data_file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()

def _expense_from_row(row: Dict[str, str]) -> Optional[Expense]:
    expense_date = row.get("date")
    amount = row.get("amount")
    category = row.get("category")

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
        note=row.get("note") or "",
    )

def read_expenses(data_file: Path) -> List[Expense]:
    ensure_file_exists(data_file)
    items: List[Expense] = []

    with data_file.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            expense = _expense_from_row(row)
            if expense is not None:
                items.append(expense)

    return items

def write_expense(expense: Expense, data_file: Path) -> None:
    ensure_file_exists(data_file)
    with data_file.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writerow(asdict(expense))

def cmd_add(args: argparse.Namespace) -> None:
    exp = Expense.from_args(args)
    write_expense(exp, args.data_file)
    print(f"Added: {exp.date}  ${exp.amount:.2f}  {exp.category}  {exp.note}")

def cmd_list(args: argparse.Namespace) -> None:
    items = read_expenses(args.data_file)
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
    items = read_expenses(args.data_file)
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

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Expense Tracker CLI")
    p.add_argument(
        "--profile", choices=PROFILES, default="prod",
        help="Configuration profile (default: prod)",
    )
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
    p_sum.add_argument("--by", choices=GROUPS, help="Override the profile grouping")
    p_sum.set_defaults(func=cmd_summary)

    return p

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.data_file, group_by = load_settings(args.profile)
    except (OSError, ValueError, OmegaConfBaseException) as error:
        parser.error(f"Cannot load {args.profile} configuration: {error}")
    if args.command == "summary" and args.by is None:
        args.by = group_by
    args.func(args)

if __name__ == "__main__":
    main()

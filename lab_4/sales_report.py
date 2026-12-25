"""Sales report: discounted totals, manager bonuses and order counts."""
import json
import sys
from pathlib import Path

ORDERS_PATH = Path(__file__).with_name("orders.json")

PAID, REFUNDED, PENDING = "paid", "refunded", "pending"

# (minimum quantity, discount), highest threshold first
QUANTITY_DISCOUNTS = ((10, 0.1), (5, 0.05))
# (sales must exceed, bonus rate), highest threshold first
BONUS_RATES = ((5000, 0.07), (2000, 0.05))
BASE_BONUS_RATE = 0.02
REPORT_PATH = "report.txt"


def discounted_amount(order: dict) -> float:
    for min_qty, discount in QUANTITY_DISCOUNTS:
        if order["qty"] >= min_qty:
            return order["amount"] - order["amount"] * discount
    return order["amount"]


def manager_bonus(sales: float) -> float:
    for threshold, rate in BONUS_RATES:
        if sales > threshold:
            return sales * rate
    return sales * BASE_BONUS_RATE


def totals_by(orders: list[dict], field: str) -> dict[str, float]:
    totals = {}
    for order in orders:
        if order["status"] == PAID:
            key = order[field]
            totals[key] = totals.get(key, 0) + discounted_amount(order)
    return totals


def money(value: float) -> str:
    return f"${value:,.2f}"


def format_totals(title: str, totals: dict[str, float]) -> list[str]:
    lines = [f"  {name}: {money(value)}" for name, value in sorted(totals.items())]
    return ["", title, *lines]


def format_bonuses(totals: dict[str, float]) -> list[str]:
    lines = [
        f"  {name}: sales {money(sales)}, bonus {money(manager_bonus(sales))}"
        for name, sales in sorted(totals.items())
    ]
    return ["", "Manager bonuses:", *lines]


def count_status(orders: list[dict], status: str) -> int:
    return sum(1 for order in orders if order["status"] == status)


def build_report(orders: list[dict]) -> str:
    region_totals = totals_by(orders, "region")
    lines = [
        "SALES REPORT",
        "============",
        *format_totals("By region:", region_totals),
        *format_totals("By category:", totals_by(orders, "category")),
        *format_bonuses(totals_by(orders, "manager")),
        "",
        f"TOTAL: {money(sum(region_totals.values()))}",
        f"Refunded orders: {count_status(orders, REFUNDED)}",
        f"Pending orders: {count_status(orders, PENDING)}",
    ]
    return "\n".join(lines) + "\n"


def save_report(report: str, path: str) -> None:
    with open(path, "w", encoding="utf-8") as file:
        file.write(report)


def load_orders(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    report = build_report(load_orders(ORDERS_PATH))
    print(report, end="")
    try:
        save_report(report, REPORT_PATH)
    except OSError as error:
        print(f"Cannot save report: {error}", file=sys.stderr)


if __name__ == "__main__":
    main()

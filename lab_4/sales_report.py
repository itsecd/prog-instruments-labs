"""Sales report generator with separated concerns and type hints."""
from typing import Iterable

Order = dict[str, object]

PAID_STATUS = "paid"
REGION_KEY = "region"
AMOUNT_KEY = "amount"

ORDERS: list[Order] = [
    {"id": 1, "region": "North", "amount": 1200.50, "status": "paid"},
    {"id": 2, "region": "South", "amount": 890.00, "status": "paid"},
    {"id": 3, "region": "North", "amount": 450.00, "status": "refunded"},
    {"id": 4, "region": "East", "amount": 620.00, "status": "paid"},
    {"id": 5, "region": "South", "amount": 310.00, "status": "pending"},
]


def filter_paid_orders(orders: Iterable[Order]) -> list[Order]:
    """Return only orders whose status is 'paid'."""
    return [order for order in orders if order["status"] == PAID_STATUS]


def total_by_region(orders: Iterable[Order]) -> dict[str, float]:
    """Sum order amounts grouped by region."""
    totals: dict[str, float] = {}
    for order in orders:
        region = str(order[REGION_KEY])
        totals[region] = totals.get(region, 0.0) + float(order[AMOUNT_KEY])
    return totals


def format_report(totals: dict[str, float]) -> str:
    """Render per-region totals and grand total as a printable string."""
    lines = [f"{region}: ${amount:,.2f}" for region, amount in sorted(totals.items())]
    lines.append(f"TOTAL: ${sum(totals.values()):,.2f}")
    return "\n".join(lines)


def main() -> None:
    """Entry point: filter, aggregate, and print the sales report."""
    paid = filter_paid_orders(ORDERS)
    totals = total_by_region(paid)
    print(format_report(totals))


if __name__ == "__main__":
    main()

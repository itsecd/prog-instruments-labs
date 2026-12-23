import argparse
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Iterable, TypedDict


class OrderRecord(TypedDict):
    customer: str
    status: str
    total: float


@dataclass
class CustomerSummary:
    order_count: int
    total: Decimal


def summarize_orders(orders: Iterable[OrderRecord]) -> dict[str, CustomerSummary]:
    """Сгруппировать выполненные заказы по клиентам в порядке их появления."""
    completed = [order for order in orders if order["status"] == "COMPLETED"]
    customers = dict.fromkeys(order["customer"] for order in completed)
    report = {}
    for customer in customers:
        customer_orders = [
            order for order in completed if order["customer"] == customer
        ]
        total = sum(
            (Decimal(str(order["total"])) for order in customer_orders),
            Decimal(0),
        )
        report[customer] = CustomerSummary(len(customer_orders), total)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Сводка заказов по клиентам")
    parser.add_argument("input", type=Path, help="JSON-отчёт из лабораторной №5")
    args = parser.parse_args()
    with args.input.open(encoding="utf-8") as file:
        orders = json.load(file, parse_float=Decimal)
    report = {
        customer: {"order_count": item.order_count, "total": format(item.total, ".2f")}
        for customer, item in summarize_orders(orders).items()
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

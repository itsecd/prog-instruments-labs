import sys

ORDERS = [
    {"id": 1, "region": "South", "category": "software", "amount": 522.99, "qty": 7, "status": "paid", "manager": "Anna"},
    {"id": 2, "region": "North", "category": "hardware", "amount": 181.50, "qty": 9, "status": "paid", "manager": "Anna"},
    {"id": 3, "region": "South", "category": "service", "amount": 2298.50, "qty": 5, "status": "pending", "manager": "Anna"},
    {"id": 4, "region": "North", "category": "software", "amount": 978.00, "qty": 14, "status": "refunded", "manager": "Boris"},
    {"id": 5, "region": "East", "category": "hardware", "amount": 775.50, "qty": 5, "status": "refunded", "manager": "Vera"},
    {"id": 6, "region": "East", "category": "hardware", "amount": 2581.50, "qty": 11, "status": "paid", "manager": "Vera"},
    {"id": 7, "region": "South", "category": "hardware", "amount": 1113.50, "qty": 5, "status": "paid", "manager": "Vera"},
    {"id": 8, "region": "East", "category": "hardware", "amount": 1295.99, "qty": 12, "status": "paid", "manager": "Vera"},
    {"id": 9, "region": "South", "category": "software", "amount": 1835.99, "qty": 5, "status": "paid", "manager": "Boris"},
    {"id": 10, "region": "South", "category": "hardware", "amount": 1349.50, "qty": 14, "status": "pending", "manager": "Anna"},
    {"id": 11, "region": "North", "category": "hardware", "amount": 1995.99, "qty": 5, "status": "paid", "manager": "Vera"},
    {"id": 12, "region": "West", "category": "service", "amount": 1504.00, "qty": 11, "status": "paid", "manager": "Anna"},
    {"id": 13, "region": "West", "category": "hardware", "amount": 2701.99, "qty": 8, "status": "paid", "manager": "Anna"},
    {"id": 14, "region": "East", "category": "software", "amount": 2511.50, "qty": 11, "status": "paid", "manager": "Anna"},
    {"id": 15, "region": "East", "category": "hardware", "amount": 352.99, "qty": 4, "status": "paid", "manager": "Vera"},
    {"id": 16, "region": "South", "category": "hardware", "amount": 1456.00, "qty": 5, "status": "paid", "manager": "Anna"},
    {"id": 17, "region": "North", "category": "software", "amount": 2956.00, "qty": 5, "status": "refunded", "manager": "Vera"},
    {"id": 18, "region": "East", "category": "hardware", "amount": 1422.50, "qty": 6, "status": "paid", "manager": "Vera"},
    {"id": 19, "region": "West", "category": "service", "amount": 2885.00, "qty": 5, "status": "paid", "manager": "Anna"},
    {"id": 20, "region": "West", "category": "software", "amount": 658.50, "qty": 7, "status": "paid", "manager": "Anna"},
]

PAID, REFUNDED, PENDING = "paid", "refunded", "pending"

# (minimum quantity, discount), highest threshold first
QUANTITY_DISCOUNTS = ((10, 0.1), (5, 0.05))
# (sales must exceed, bonus rate), highest threshold first
BONUS_RATES = ((5000, 0.07), (2000, 0.05))
BASE_BONUS_RATE = 0.02
REPORT_PATH = "report.txt"

def discounted_amount(order):
    for min_qty, discount in QUANTITY_DISCOUNTS:
        if order["qty"] >= min_qty:
            return order["amount"] - order["amount"] * discount
    return order["amount"]

def manager_bonus(sales):
    for threshold, rate in BONUS_RATES:
        if sales > threshold:
            return sales * rate
    return sales * BASE_BONUS_RATE

def totals_by(orders, field):
    totals = {}
    for order in orders:
        if order["status"] == PAID:
            key = order[field]
            totals[key] = totals.get(key, 0) + discounted_amount(order)
    return totals

def money(value):
    return f"${value:,.2f}"

def format_totals(title, totals):
    lines = [f"  {name}: {money(value)}" for name, value in sorted(totals.items())]
    return ["", title, *lines]

def format_bonuses(totals):
    lines = [
        f"  {name}: sales {money(sales)}, bonus {money(manager_bonus(sales))}"
        for name, sales in sorted(totals.items())
    ]
    return ["", "Manager bonuses:", *lines]

def count_status(orders, status):
    return sum(1 for order in orders if order["status"] == status)

def build_report(orders):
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

def save_report(report, path):
    with open(path, "w", encoding="utf-8") as file:
        file.write(report)

def main():
    report = build_report(ORDERS)
    print(report, end="")
    try:
        save_report(report, REPORT_PATH)
    except OSError as error:
        print(f"Cannot save report: {error}", file=sys.stderr)

if __name__ == "__main__":
    main()

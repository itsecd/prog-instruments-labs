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

def build_report(path="report.txt"):
    report = ""
    report = report + "SALES REPORT\n"
    report = report + "============\n"
    # regions
    region_totals = {}
    for order in ORDERS:
        if order["status"] == PAID:
            amount = order["amount"]
            if order["qty"] >= 10:
                amount = amount - amount * 0.1
            elif order["qty"] >= 5:
                amount = amount - amount * 0.05
            if order["region"] not in region_totals:
                region_totals[order["region"]] = 0
            region_totals[order["region"]] = region_totals[order["region"]] + amount
    report = report + "\nBy region:\n"
    for key in sorted(region_totals):
        report = report + "  " + key + ": $" + "{:,.2f}".format(region_totals[key]) + "\n"
    # categories
    category_totals = {}
    for order in ORDERS:
        if order["status"] == PAID:
            amount = order["amount"]
            if order["qty"] >= 10:
                amount = amount - amount * 0.1
            elif order["qty"] >= 5:
                amount = amount - amount * 0.05
            if order["category"] not in category_totals:
                category_totals[order["category"]] = 0
            category_totals[order["category"]] = category_totals[order["category"]] + amount
    report = report + "\nBy category:\n"
    for key in sorted(category_totals):
        report = report + "  " + key + ": $" + "{:,.2f}".format(category_totals[key]) + "\n"
    # managers
    manager_totals = {}
    for order in ORDERS:
        if order["status"] == PAID:
            amount = order["amount"]
            if order["qty"] >= 10:
                amount = amount - amount * 0.1
            elif order["qty"] >= 5:
                amount = amount - amount * 0.05
            if order["manager"] not in manager_totals:
                manager_totals[order["manager"]] = 0
            manager_totals[order["manager"]] = manager_totals[order["manager"]] + amount
    report = report + "\nManager bonuses:\n"
    for key in sorted(manager_totals):
        if manager_totals[key] > 5000:
            bonus = manager_totals[key] * 0.07
        elif manager_totals[key] > 2000:
            bonus = manager_totals[key] * 0.05
        else:
            bonus = manager_totals[key] * 0.02
        report = report + "  " + key + ": sales $" + "{:,.2f}".format(manager_totals[key]) + ", bonus $" + "{:,.2f}".format(bonus) + "\n"
    # totals
    total = 0
    for key in region_totals:
        total = total + region_totals[key]
    report = report + "\nTOTAL: $" + "{:,.2f}".format(total) + "\n"
    refunded = 0
    pending = 0
    for order in ORDERS:
        if order["status"] == REFUNDED:
            refunded = refunded + 1
        if order["status"] == PENDING:
            pending = pending + 1
    report = report + "Refunded orders: " + str(refunded) + "\n"
    report = report + "Pending orders: " + str(pending) + "\n"
    print(report, end="")
    try:
        file = open(path, "w")
        file.write(report)
    except:
        pass

build_report()

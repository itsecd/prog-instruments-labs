orders = [
    {"id": 1, "region": "North", "amount": 1200.50, "status": "paid"},
    {"id": 2, "region": "South", "amount": 890.00, "status": "paid"},
    {"id": 3, "region": "North", "amount": 450.00, "status": "refunded"},
    {"id": 4, "region": "East", "amount": 620.00, "status": "paid"},
    {"id": 5, "region": "South", "amount": 310.00, "status": "pending"},
]

totals = {}
for o in orders:
    if o["status"] == "paid":
        if o["region"] not in totals:
            totals[o["region"]] = 0
        totals[o["region"]] += o["amount"]

for r in sorted(totals):
    print(f"{r}: ${totals[r]:,.2f}")
print(f"TOTAL: ${sum(totals.values()):,.2f}")

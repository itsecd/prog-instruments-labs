"""
app_original.py
----------------
Order Analytics Engine — BASELINE (unoptimized) implementation.

Given a list of order records, this application:
  1. Detects duplicate order_ids in the dataset.
  2. Computes total revenue per customer.
  3. Computes total revenue per region.
  4. Flags orders placed by customers on a fraud-review watchlist.
  5. Produces a ranked "top spenders" report.
  6. Builds a human-readable text report of all findings.

This version is written the way a lot of real-world "it works" code
gets written: correct, but with several classic performance
anti-patterns baked in on purpose so they can be measured and then
fixed in app_optimized.py:

  BOTTLENECK 1 - find_duplicate_orders(): O(n^2) nested-loop duplicate
                 detection instead of a single-pass hash lookup.
  BOTTLENECK 2 - revenue_per_customer(): re-scans the ENTIRE order list
                 once per customer (O(customers * n)) instead of a
                 single O(n) aggregation pass.
  BOTTLENECK 3 - flag_watchlist_orders(): uses `customer_id in list`
                 membership testing (O(k) per check) instead of O(1)
                 set membership.
  BOTTLENECK 4 - top_spenders(): re-sorts the growing result list
                 inside a loop (O(n log n) per iteration) instead of
                 sorting once at the end.
  BOTTLENECK 5 - build_report(): builds the final report string with
                 repeated `+=` concatenation instead of str.join(),
                 which is quadratic in CPython for large outputs.
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data_generator import generate_orders, FLAGGED_CUSTOMERS


# ---------------------------------------------------------------------------
# BOTTLENECK 1: O(n^2) duplicate detection
# ---------------------------------------------------------------------------
def find_duplicate_orders(orders):
    """Return the set of order_ids that appear more than once."""
    duplicates = set()
    for i in range(len(orders)):
        for j in range(len(orders)):
            if i != j and orders[i]["order_id"] == orders[j]["order_id"]:
                duplicates.add(orders[i]["order_id"])
    return duplicates


# ---------------------------------------------------------------------------
# BOTTLENECK 2: O(customers * n) revenue aggregation
# ---------------------------------------------------------------------------
def revenue_per_customer(orders):
    """Return {customer_id: total_revenue} by re-scanning the full
    order list once for every distinct customer."""
    customer_ids = []
    for order in orders:
        if order["customer_id"] not in customer_ids:   # O(k) membership check
            customer_ids.append(order["customer_id"])

    result = {}
    for cust in customer_ids:
        total = 0.0
        for order in orders:                            # full re-scan per customer
            if order["customer_id"] == cust:
                total += order["quantity"] * order["unit_price"]
        result[cust] = total
    return result


# ---------------------------------------------------------------------------
# Revenue per region (kept simple in both versions; not a target bottleneck,
# included so the report has full content parity).
# ---------------------------------------------------------------------------
def revenue_per_region(orders):
    result = {}
    for order in orders:
        region = order["region"]
        amount = order["quantity"] * order["unit_price"]
        if region not in result:
            result[region] = 0.0
        result[region] += amount
    return result


# ---------------------------------------------------------------------------
# BOTTLENECK 3: O(k) list membership test per order
# ---------------------------------------------------------------------------
def flag_watchlist_orders(orders, watchlist):
    """Return the list of orders placed by a customer on the watchlist.
    `watchlist` is passed in as a plain list, and membership is checked
    with `in`, which is O(k) for a list."""
    flagged = []
    for order in orders:
        if order["customer_id"] in watchlist:   # O(k) list scan every time
            flagged.append(order)
    return flagged


# ---------------------------------------------------------------------------
# BOTTLENECK 4: repeated re-sorting inside the loop
# ---------------------------------------------------------------------------
def top_spenders(customer_revenue, top_n=10):
    """Return the top_n customers by revenue, re-sorting the result
    list on every single insertion instead of sorting once at the end."""
    ranked = []
    for cust, total in customer_revenue.items():
        ranked.append((cust, total))
        # Secondary key (customer_id) keeps ranking deterministic when
        # revenue totals tie; sorting is still done on every insertion,
        # which is the bottleneck being measured.
        ranked.sort(key=lambda x: (-x[1], x[0]))         # O(n log n) every time
    return ranked[:top_n]


# ---------------------------------------------------------------------------
# BOTTLENECK 5: quadratic string concatenation
# ---------------------------------------------------------------------------
def build_report(duplicates, customer_revenue, region_revenue, flagged, top_n):
    report = ""
    report += "=" * 60 + "\n"
    report += "ORDER ANALYTICS REPORT (baseline/original)\n"
    report += "=" * 60 + "\n\n"

    report += f"Duplicate order_ids found: {len(duplicates)}\n"
    for dup_id in sorted(duplicates):
        report += f"  - duplicate order_id: {dup_id}\n"     # += in a loop

    report += "\nRevenue per region:\n"
    for region in sorted(region_revenue):
        report += f"  {region:10s}: {region_revenue[region]:,.2f}\n"

    report += f"\nWatchlist-flagged orders: {len(flagged)}\n"
    for order in flagged:
        report += (f"  - order_id {order['order_id']} "
                    f"customer {order['customer_id']} "
                    f"amount {order['quantity'] * order['unit_price']:.2f}\n")

    report += "\nTop spenders:\n"
    for rank, (cust, total) in enumerate(top_n, start=1):
        report += f"  {rank:2d}. {cust:10s}  {total:,.2f}\n"

    report += f"\nTotal distinct customers analyzed: {len(customer_revenue)}\n"
    return report


def run(n_orders=20000):
    orders = generate_orders(n_orders=n_orders)

    duplicates = find_duplicate_orders(orders)
    customer_revenue = revenue_per_customer(orders)
    region_revenue = revenue_per_region(orders)
    flagged = flag_watchlist_orders(orders, FLAGGED_CUSTOMERS)
    top_n = top_spenders(customer_revenue, top_n=10)

    report = build_report(duplicates, customer_revenue, region_revenue, flagged, top_n)
    return {
        "orders": orders,
        "duplicates": duplicates,
        "customer_revenue": customer_revenue,
        "region_revenue": region_revenue,
        "flagged": flagged,
        "top_n": top_n,
        "report": report,
    }


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    result = run(n_orders=n)
    print(result["report"])
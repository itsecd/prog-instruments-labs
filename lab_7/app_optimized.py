"""
app_optimized.py
----------------
Order Analytics Engine — OPTIMIZED implementation.

Тот же функционал, что и в app_original.py, но с исправленными
узкими местами (bottlenecks), найденными профайлером:

  BOTTLENECK 1 - find_duplicate_orders(): O(n^2) -> O(n) через collections.Counter.
  BOTTLENECK 2 - revenue_per_customer(): O(customers * n) -> O(n) одним проходом.
  BOTTLENECK 3 - flag_watchlist_orders(): O(k) list-поиск -> O(1) set-поиск.
  BOTTLENECK 4 - top_spenders(): пересортировка на каждой вставке -> одна сортировка.
  BOTTLENECK 5 - build_report(): квадратичная конкатенация += -> list + str.join().
"""

import sys
import os
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data_generator import generate_orders, FLAGGED_CUSTOMERS


# ---------------------------------------------------------------------------
# BOTTLENECK 1 fixed: O(n) duplicate detection via Counter
# ---------------------------------------------------------------------------
def find_duplicate_orders(orders):
    """Return the set of order_ids that appear more than once."""
    counts = Counter(order["order_id"] for order in orders)
    return {order_id for order_id, count in counts.items() if count > 1}


# ---------------------------------------------------------------------------
# BOTTLENECK 2 fixed: O(n) single-pass revenue aggregation
# ---------------------------------------------------------------------------
def revenue_per_customer(orders):
    """Return {customer_id: total_revenue} in a single pass over orders."""
    result = {}
    for order in orders:
        cust = order["customer_id"]
        amount = order["quantity"] * order["unit_price"]
        result[cust] = result.get(cust, 0.0) + amount
    return result


# ---------------------------------------------------------------------------
# Revenue per region (kept simple; not a target bottleneck)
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
# BOTTLENECK 3 fixed: O(1) membership test via set
# ---------------------------------------------------------------------------
def flag_watchlist_orders(orders, watchlist):
    """Return the list of orders placed by a customer on the watchlist."""
    watchlist_set = set(watchlist)
    flagged = []
    for order in orders:
        if order["customer_id"] in watchlist_set:
            flagged.append(order)
    return flagged


# ---------------------------------------------------------------------------
# BOTTLENECK 4 fixed: single sort at the end
# ---------------------------------------------------------------------------
def top_spenders(customer_revenue, top_n=10):
    """Return the top_n customers by revenue, sorted once."""
    ranked = sorted(
        customer_revenue.items(),
        key=lambda x: (-x[1], x[0]),
    )
    return ranked[:top_n]


# ---------------------------------------------------------------------------
# BOTTLENECK 5 fixed: linear string assembly via list + join
# ---------------------------------------------------------------------------
def build_report(duplicates, customer_revenue, region_revenue, flagged, top_n):
    lines = []
    lines.append("=" * 60 + "\n")
    lines.append("ORDER ANALYTICS REPORT (baseline/original)\n")
    lines.append("=" * 60 + "\n\n")

    lines.append(f"Duplicate order_ids found: {len(duplicates)}\n")
    for dup_id in sorted(duplicates):
        lines.append(f"  - duplicate order_id: {dup_id}\n")

    lines.append("\nRevenue per region:\n")
    for region in sorted(region_revenue):
        lines.append(f"  {region:10s}: {region_revenue[region]:,.2f}\n")

    lines.append(f"\nWatchlist-flagged orders: {len(flagged)}\n")
    for order in flagged:
        lines.append(
            f"  - order_id {order['order_id']} "
            f"customer {order['customer_id']} "
            f"amount {order['quantity'] * order['unit_price']:.2f}\n"
        )

    lines.append("\nTop spenders:\n")
    for rank, (cust, total) in enumerate(top_n, start=1):
        lines.append(f"  {rank:2d}. {cust:10s}  {total:,.2f}\n")

    lines.append(f"\nTotal distinct customers analyzed: {len(customer_revenue)}\n")
    return "".join(lines)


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
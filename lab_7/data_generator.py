"""
data_generator.py
------------------
Generates a deterministic synthetic dataset of e-commerce order records.
Used by both the original and optimized applications so that results
are directly comparable and the whole project is self-contained
(no external input files are required).
"""

import random

CUSTOMERS = [f"CUST{n:05d}" for n in range(1, 2001)]     # 2,000 unique customers
PRODUCTS = [f"SKU{n:04d}" for n in range(1, 501)]         # 500 unique products
REGIONS = ["NORTH", "SOUTH", "EAST", "WEST", "CENTRAL"]

# A subset of customers flagged for fraud review (used for membership tests)
FLAGGED_CUSTOMERS = [f"CUST{n:05d}" for n in random.sample(range(1, 2001), 150)]


def generate_orders(n_orders: int = 20000, duplicate_rate: float = 0.03):
    """
    Generates a list of order dicts:
        {
            "order_id": int,
            "customer_id": str,
            "product_id": str,
            "region": str,
            "quantity": int,
            "unit_price": float,
        }

    A configurable fraction of orders are exact duplicates (same order_id
    appearing twice), simulating a real-world data-quality issue that the
    application must detect.
    """
    random.seed(42)  # reseed on every call so repeated runs are identical
    orders = []
    next_id = 1

    n_unique = int(n_orders * (1 - duplicate_rate))

    for _ in range(n_unique):
        order = {
            "order_id": next_id,
            "customer_id": random.choice(CUSTOMERS),
            "product_id": random.choice(PRODUCTS),
            "region": random.choice(REGIONS),
            "quantity": random.randint(1, 10),
            "unit_price": round(random.uniform(5.0, 500.0), 2),
        }
        orders.append(order)
        next_id += 1

    # Inject duplicates: re-append copies of random existing orders,
    # reusing their order_id (this is the "bug" the analytics engine
    # must catch).
    n_dupes = n_orders - n_unique
    for _ in range(n_dupes):
        dupe = dict(random.choice(orders))
        orders.append(dupe)

    random.shuffle(orders)
    return orders
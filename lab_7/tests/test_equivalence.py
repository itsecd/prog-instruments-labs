"""Проверка эквивалентности результатов original и optimized."""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import app_original
import app_optimized


def test_equivalence():
    for n in [100, 500, 1000]:
        orig = app_original.run(n_orders=n)
        opt = app_optimized.run(n_orders=n)

        assert orig["duplicates"] == opt["duplicates"], f"duplicates mismatch for n={n}"
        assert orig["customer_revenue"] == opt["customer_revenue"], f"customer_revenue mismatch for n={n}"
        assert orig["region_revenue"] == opt["region_revenue"], f"region_revenue mismatch for n={n}"
        assert orig["flagged"] == opt["flagged"], f"flagged mismatch for n={n}"
        assert orig["top_n"] == opt["top_n"], f"top_n mismatch for n={n}"
        assert orig["report"] == opt["report"], f"report mismatch for n={n}"

    print("Equivalence tests passed for all sizes.")


if __name__ == "__main__":
    test_equivalence()
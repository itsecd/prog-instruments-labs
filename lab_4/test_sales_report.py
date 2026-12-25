import pytest

from sales_report import build_report, discounted_amount, manager_bonus, totals_by


@pytest.mark.parametrize("qty, expected", [(4, 100), (5, 95), (9, 95), (10, 90)])
def test_discounted_amount(qty, expected):
    assert discounted_amount({"amount": 100, "qty": qty}) == pytest.approx(expected)


@pytest.mark.parametrize("sales, expected", [(2000, 40), (3000, 150), (5000, 250), (6000, 420)])
def test_manager_bonus(sales, expected):
    assert manager_bonus(sales) == pytest.approx(expected)


def test_totals_count_only_paid_orders():
    orders = [
        {"region": "North", "amount": 100, "qty": 1, "status": "paid"},
        {"region": "North", "amount": 500, "qty": 1, "status": "refunded"},
    ]
    assert totals_by(orders, "region") == {"North": 100}


def test_report_for_empty_list():

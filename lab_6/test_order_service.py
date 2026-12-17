import json
from unittest.mock import mock_open, patch

import pytest

from lab_6.order_service import OrderProcessor


@pytest.fixture
def processor(tmp_path):
    db_file = tmp_path / "test_orders.json"
    return OrderProcessor(db_path=str(db_file))


@pytest.mark.parametrize(
    ("items", "expected_total"),
    [
        ([{"type": "book", "price": 100.0}], 95.0),
        ([{"type": "electronics", "price": 1000.0}], 850.0),
        ([{"type": "food", "price": 200.0}], 200.0),
        (
            [{"type": "book", "price": 100.0}, {"type": "electronics", "price": 100.0}],
            180.0,
        ),
    ],
)
def test_calculate_total_price_discounts(processor, items, expected_total):
    assert processor._calculate_total_price(items) == expected_total


def test_calculate_negative_price_raises_error(processor):
    with pytest.raises(ValueError, match="отрицательной"):
        processor._calculate_total_price([{"type": "book", "price": -50.0}])


@pytest.mark.parametrize(
    "invalid_data",
    [
        None,
        {},
        {"items": [{"type": "book", "price": 10}]},
        {"id": "1", "items": []},
    ],
)
def test_process_invalid_order_returns_false(processor, invalid_data):
    assert processor.process_order(invalid_data) is False
    assert processor.total_processed_orders == 0


def test_process_valid_order_creates_file(processor):
    order = {
        "id": "ord-1",
        "items": [{"type": "food", "price": 500.0}],
    }
    result = processor.process_order(order)

    assert result is True
    assert processor.total_processed_orders == 1

    with open(processor.db_path, encoding="utf-8") as f:
        saved_data = json.loads(f.readline())
    assert saved_data["order_id"] == "ord-1"
    assert saved_data["total"] == 500.0


def test_process_order_writes_to_file_with_mock():
    proc = OrderProcessor(db_path="fake_path.json")
    order = {"id": "ord-mock", "items": [{"type": "food", "price": 100.0}]}

    m_open = mock_open()
    with patch("builtins.open", m_open):
        result = proc.process_order(order)

    assert result is True
    m_open.assert_called_once_with("fake_path.json", "a", encoding="utf-8")
    handle = m_open()
    handle.write.assert_called_once()


def test_delete_all_orders_wrong_password(processor, monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "super_pass")
    proc = OrderProcessor(db_path=processor.db_path)

    with open(proc.db_path, "w", encoding="utf-8") as f:
        f.write("data")

    assert proc.delete_all_orders("wrong_pass") is False


def test_delete_all_orders_with_mock_remove(monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "correct_pass")
    proc = OrderProcessor(db_path="some_db.json")

    with (
        patch("os.path.exists", return_value=True) as mock_exists,
        patch("os.remove") as mock_remove,
    ):
        result = proc.delete_all_orders("correct_pass")

    assert result is True
    mock_exists.assert_called_once_with("some_db.json")
    mock_remove.assert_called_once_with("some_db.json")

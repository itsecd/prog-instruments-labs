import json
from unittest.mock import patch

import pytest

from order_system import Order, OrderSystem

# --- Простые тесты (AAA) ---


def test_order_total_without_discount():
    # Arrange
    order = Order(order_id=1, user_id=1005, item="Keyboard", quantity=2, price=1500.0)
    # Act
    total = order.total
    # Assert
    assert total == 3000.0


def test_order_total_with_discount():
    # Arrange
    order = Order(
        order_id=2, user_id=1005, item="Mouse", quantity=10, price=500.0, discount=0.1
    )
    # Act
    total = order.total
    # Assert
    assert total == 4500.0


def test_authenticate_success():
    system = OrderSystem("unused.json")
    user_id = system.authenticate("alice", "strong-password")
    assert user_id == 1005


def test_authenticate_unknown_user_raises():
    system = OrderSystem("unused.json")
    with pytest.raises(PermissionError, match="Unknown user"):
        system.authenticate("charlie", "any")


def test_authenticate_wrong_password_raises():
    system = OrderSystem("unused.json")
    with pytest.raises(PermissionError, match="Bad credentials"):
        system.authenticate("alice", "wrong")


# --- Нетривиальный тест 1: Параметризация (граничные значения) ---


@pytest.mark.parametrize(
    "item,qty,price,expected_error",
    [
        ("", 1, 100.0, "Empty item name"),
        ("   ", 1, 100.0, "Empty item name"),
        ("Laptop", 0, 1000.0, "Quantity out of range"),
        ("Laptop", 101, 1000.0, "Quantity out of range"),
        ("Laptop", 1, 0.0, "Price out of range"),
        ("Laptop", 1, 50001.0, "Price out of range"),
    ],
)
def test_validate_order_invalid_values(item, qty, price, expected_error):
    system = OrderSystem("unused.json")
    with pytest.raises(ValueError, match=expected_error):
        system.validate_order(1, 1005, item, qty, price)


# --- Нетривиальный тест 2: Мок платёжного шлюза (успешная оплата) ---


@patch("order_system.PaymentGateway.charge", return_value="TX-1005-123")
def test_create_and_pay_success_with_mock(mock_charge, tmp_path):
    storage = tmp_path / "orders.json"
    system = OrderSystem(str(storage))

    system.create_and_pay(
        user_id=1005, item="Keyboard", qty=2, price=1500.0, token="valid-secret-token"
    )

    mock_charge.assert_called_once_with(1005, 3000.0, "valid-secret-token")
    assert len(system.orders) == 1
    assert system.orders[0].order_id == 1
    assert storage.exists()


# --- Нетривиальный тест 3: Stub / side_effect (ретрай с таймаутом) ---


@patch("order_system.time.sleep", return_value=None)
@patch("order_system.PaymentGateway.charge")
def test_create_and_pay_retry_succeeds_on_second_attempt(
    mock_charge, mock_sleep, tmp_path
):
    mock_charge.side_effect = [ConnectionError("Timeout"), "TX-OK"]
    storage = tmp_path / "orders.json"
    system = OrderSystem(str(storage))

    system.create_and_pay(1005, "Mouse", 10, 500.0, "valid-secret-token")

    assert mock_charge.call_count == 2
    mock_sleep.assert_called_once_with(0.1)
    assert len(system.orders) == 1


# --- Нетривиальный тест 4: Откат при трёх неудачах ---


@patch("order_system.time.sleep", return_value=None)
@patch("order_system.PaymentGateway.charge", side_effect=ConnectionError("Timeout"))
def test_create_and_pay_rolls_back_after_three_failures(
    mock_charge, mock_sleep, tmp_path
):
    storage = tmp_path / "orders.json"
    system = OrderSystem(str(storage))

    system.create_and_pay(1005, "Keyboard", 2, 1500.0, "valid-secret-token")

    assert mock_charge.call_count == 3
    assert system.orders == []
    data = json.loads(storage.read_text(encoding="utf-8"))
    assert data == []


# --- Тест загрузки/сохранения (Fake storage через tmp_path) ---


def test_load_existing_orders_from_file(tmp_path):
    storage = tmp_path / "orders.json"
    initial = [
        {
            "order_id": 1,
            "user_id": 1005,
            "item": "Keyboard",
            "quantity": 2,
            "price": 1500.0,
            "discount": 0.0,
        }
    ]
    storage.write_text(json.dumps(initial), encoding="utf-8")

    system = OrderSystem(str(storage))
    system.load()

    assert len(system.orders) == 1
    assert system.orders[0].item == "Keyboard"
    assert system.orders[0].total == 3000.0


def test_build_report_returns_totals():
    system = OrderSystem("unused.json")
    system.orders = [
        Order(1, 1005, "A", 1, 100.0),
        Order(2, 1005, "B", 2, 200.0),
    ]
    report = system.build_report()
    assert report == {"orders_count": 2, "total_revenue": 500.0}

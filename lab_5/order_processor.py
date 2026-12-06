import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from logging_config import setup_logging

logger = logging.getLogger("order_service")


@dataclass
class OrderItem:
    sku: str
    name: str
    quantity: int
    unit_price: float

    @property
    def total_price(self) -> float:
        return round(self.quantity * self.unit_price, 2)


@dataclass
class Order:
    order_id: str
    customer_email: str
    items: List[OrderItem] = field(default_factory=list)
    promo_code: Optional[str] = None
    status: str = "NEW"


class InventoryError(Exception):
    """Ошибка нехватки товара на складе."""


class PaymentError(Exception):
    """Ошибка при проведении оплаты."""


class OrderProcessor:
    PROMO_DISCOUNTS: Dict[str, float] = {
        "WELCOME10": 0.10,
        "VIP20": 0.20,
    }

    def __init__(self, stock: Dict[str, int]) -> None:
        self.stock = stock.copy()
        self.processed_orders: List[Dict[str, object]] = []
        logger.info("Инициализирован OrderProcessor. Позиций на складе: %d", len(self.stock))

    def validate_order(self, order: Order) -> None:
        logger.debug("Запуск валидации заказа %s для %s", order.order_id, order.customer_email)
        if not order.items:
            raise ValueError(f"Заказ {order.order_id} не содержит товаров")
        if "@" not in order.customer_email:
            raise ValueError(f"Некорректный email клиента: {order.customer_email}")
        for item in order.items:
            if item.quantity <= 0 or item.unit_price < 0:
                raise ValueError(f"Некорректные параметры позиции {item.sku}")

    def check_and_reserve_stock(self, order: Order) -> None:
        for item in order.items:
            available = self.stock.get(item.sku, 0)
            if available < item.quantity:
                raise InventoryError(
                    f"Недостаточно товара {item.sku}: запрошено {item.quantity}, доступно {available}"
                )
        for item in order.items:
            self.stock[item.sku] -= item.quantity
            logger.debug("Зарезервировано %d ед. товара %s (остаток: %d)", item.quantity, item.sku, self.stock[item.sku])
            if self.stock[item.sku] == 0:
                logger.warning("Товар %s полностью закончился на складе после заказа %s", item.sku, order.order_id)

    def calculate_total(self, order: Order) -> float:
        subtotal = sum(item.total_price for item in order.items)
        discount_rate = 0.0
        if order.promo_code:
            code = order.promo_code.upper()
            if code in self.PROMO_DISCOUNTS:
                discount_rate = self.PROMO_DISCOUNTS[code]
                logger.debug("Применён промокод %s (-%.0f%%) к заказу %s", code, discount_rate * 100, order.order_id)
            else:
                logger.warning("Неизвестный промокод '%s' в заказе %s — скидка не применена", order.promo_code, order.order_id)
        return round(subtotal * (1 - discount_rate), 2)

    def charge_customer(self, order: Order, amount: float) -> None:
        if amount > 50000:
            raise PaymentError(
                f"Превышен лимит разовой транзакции для заказа {order.order_id}: {amount}"
            )

    def process_order(self, order: Order) -> bool:
        try:
            self.validate_order(order)
            self.check_and_reserve_stock(order)
            total_amount = self.calculate_total(order)
            self.charge_customer(order, total_amount)
            order.status = "COMPLETED"
            self.processed_orders.append(
                {
                    "order_id": order.order_id,
                    "customer": order.customer_email,
                    "total": total_amount,
                    "status": order.status,
                }
            )
            logger.info("Заказ %s успешно обработан. Итоговая сумма: %.2f руб.", order.order_id, total_amount)
            return True
        except (ValueError, InventoryError) as exc:
            order.status = "FAILED"
            logger.error("Ошибка обработки заказа %s: %s", order.order_id, exc)
            return False
        except PaymentError:
            order.status = "FAILED"
            logger.exception("Критическая ошибка оплаты заказа %s", order.order_id)
            return False

    def export_report(self, output_path: Path) -> None:
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(self.processed_orders, file, indent=2, ensure_ascii=False)
        logger.info("Отчёт по %d выполненным заказам сохранён в %s", len(self.processed_orders), output_path)


def run_demo() -> None:
    setup_logging()
    initial_stock = {"LAPTOP-01": 5, "MOUSE-02": 12, "KEYBOARD-03": 2}
    processor = OrderProcessor(initial_stock)

    sample_orders = [
        Order(
            order_id="ORD-1001",
            customer_email="alice@example.com",
            items=[OrderItem("LAPTOP-01", "Ultrabook", 1, 42000.0)],
            promo_code="WELCOME10",
        ),
        Order(
            order_id="ORD-1002",
            customer_email="bob@example.com",
            items=[OrderItem("MOUSE-02", "Wireless Mouse", 2, 1500.0)],
            promo_code="UNKNOWN_CODE",
        ),
        Order(
            order_id="ORD-1003",
            customer_email="charlie@example.com",
            items=[OrderItem("KEYBOARD-03", "Mechanical Keyboard", 5, 6000.0)],
        ),
        Order(
            order_id="ORD-1004",
            customer_email="invalid-email",
            items=[OrderItem("MOUSE-02", "Wireless Mouse", 1, 1500.0)],
        ),
        Order(
            order_id="ORD-1005",
            customer_email="vip@example.com",
            items=[OrderItem("LAPTOP-01", "Ultrabook", 2, 42000.0)],
        ),
    ]

    for order in sample_orders:
        processor.process_order(order)

    processor.export_report(Path("orders_report.json"))


if __name__ == "__main__":
    run_demo()

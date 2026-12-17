import json
import logging
import os
import random
import time
from dataclasses import asdict, dataclass

from logging_config import setup_logging

logger = logging.getLogger("order_system")


@dataclass
class Order:
    order_id: int
    user_id: int
    item: str
    quantity: int
    price: float
    discount: float = 0.0

    @property
    def total(self) -> float:
        subtotal = self.quantity * self.price
        return round(subtotal * (1 - self.discount), 2)


class PaymentGateway:
    def charge(self, user_id: int, amount: float, token: str) -> str:
        start = time.perf_counter()
        logger.info("Starting payment charge: user_id=%s, amount=%.2f", user_id, amount)
        delay = random.uniform(0.05, 0.3)
        time.sleep(delay)
        if token != "valid-secret-token":
            logger.error("Payment declined for user_id=%s: invalid token", user_id)
            raise ValueError("Payment declined: invalid token")
        if random.random() < 0.2:
            logger.warning(
                "Payment gateway timeout for user_id=%s, amount=%.2f", user_id, amount
            )
            raise ConnectionError("Gateway timeout")
        tx_id = f"TX-{user_id}-{int(time.time() * 1000)}"
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "Payment succeeded: user_id=%s, tx_id=%s, amount=%.2f, duration_ms=%.1f",
            user_id,
            tx_id,
            amount,
            elapsed_ms,
        )
        return tx_id


class OrderSystem:
    def __init__(self, storage_path: str) -> None:
        self.storage_path = storage_path
        self.orders: list[Order] = []
        self.gateway = PaymentGateway()
        logger.debug("OrderSystem initialized with storage_path=%s", storage_path)

    def load(self) -> None:
        if not os.path.exists(self.storage_path):
            logger.info(
                "Storage file %s not found, starting with empty order list",
                self.storage_path,
            )
            self.orders = []
            return
        try:
            with open(self.storage_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            self.orders = [Order(**item) for item in raw]
            logger.info("Loaded %d orders from %s", len(self.orders), self.storage_path)
        except Exception:
            logger.critical(
                "Failed to load orders from %s", self.storage_path, exc_info=True
            )
            raise

    def save(self) -> None:
        try:
            with open(self.storage_path, "w", encoding="utf-8") as f:
                json.dump(
                    [asdict(o) for o in self.orders], f, ensure_ascii=False, indent=2
                )
            logger.debug("Saved %d orders to %s", len(self.orders), self.storage_path)
        except OSError:
            logger.exception("Failed to save orders to %s", self.storage_path)
            raise

    def authenticate(self, username: str, password: str) -> int:
        users = {"alice": "strong-password", "bob": "qwerty"}
        if username not in users:
            logger.warning("Authentication failed: unknown username=%s", username)
            raise PermissionError("Unknown user")
        if users[username] != password:
            # ВАЖНО: сам пароль НЕ логируем
            logger.warning(
                "Authentication failed: invalid credentials for username=%s", username
            )
            raise PermissionError("Bad credentials")
        user_id = 1000 + len(username)
        logger.info(
            "User authenticated successfully: username=%s, user_id=%s",
            username,
            user_id,
        )
        return user_id

    def validate_order(
        self, order_id: int, user_id: int, item: str, qty: int, price: float
    ) -> Order:
        if not item or not item.strip():
            logger.error(
                "Order validation failed: empty item name, order_id=%s", order_id
            )
            raise ValueError("Empty item name")
        if qty <= 0 or qty > 100:
            logger.warning("Invalid quantity=%s for order_id=%s", qty, order_id)
            raise ValueError("Quantity out of range")
        if price <= 0 or price > 50000:
            logger.warning("Invalid price=%s for order_id=%s", price, order_id)
            raise ValueError("Price out of range")
        discount = 0.1 if qty >= 10 else (0.05 if qty >= 5 else 0.0)
        if discount > 0:
            logger.debug("Applied discount=%.2f to order_id=%s", discount, order_id)
        return Order(order_id, user_id, item.strip(), qty, price, discount)

    def create_and_pay(
        self, user_id: int, item: str, qty: int, price: float, token: str
    ) -> None:
        next_id = (self.orders[-1].order_id + 1) if self.orders else 1
        order = self.validate_order(next_id, user_id, item, qty, price)
        self.orders.append(order)
        self.save()
        logger.info(
            "Order created: order_id=%s, user_id=%s, item='%s', qty=%s, total=%.2f",
            order.order_id,
            user_id,
            order.item,
            order.quantity,
            order.total,
        )
        attempts = 0
        while attempts < 3:
            attempts += 1
            try:
                self.gateway.charge(user_id, order.total, token)
                logger.info(
                    "Order %s paid successfully on attempt %s", order.order_id, attempts
                )
                return
            except ConnectionError as exc:
                logger.warning(
                    "Payment attempt %s/3 failed for order_id=%s: %s",
                    attempts,
                    order.order_id,
                    exc,
                )
                time.sleep(0.1)
        logger.error(
            "Payment failed for order_id=%s after 3 attempts, rolling back",
            order.order_id,
        )
        self.orders.remove(order)
        self.save()

    def print_report(self) -> None:
        total_sum = sum(o.total for o in self.orders)
        logger.info(
            "Report generated: orders_count=%d, total_revenue=%.2f",
            len(self.orders),
            round(total_sum, 2),
        )
        for o in self.orders:
            logger.debug(
                "Order details: order_id=%s, user_id=%s, item='%s', qty=%s, total=%.2f",
                o.order_id,
                o.user_id,
                o.item,
                o.quantity,
                o.total,
            )


def main() -> None:
    setup_logging(logging.DEBUG)
    logger.info("Application started")
    try:
        system = OrderSystem("orders.json")
        system.load()
        user_id = system.authenticate("alice", "strong-password")
        system.create_and_pay(user_id, "Keyboard", 2, 1500.0, "valid-secret-token")
        system.create_and_pay(user_id, "Mouse", 10, 500.0, "valid-secret-token")
        system.print_report()
    except Exception:
        logger.critical("Unhandled fatal error in main()", exc_info=True)
        raise
    finally:
        logger.info("Application finished")


if __name__ == "__main__":
    main()

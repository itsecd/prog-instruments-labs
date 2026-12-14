import json
import os
import random
import time
from dataclasses import dataclass, asdict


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
        # имитация сетевого запроса
        delay = random.uniform(0.05, 0.3)
        time.sleep(delay)
        if token != "valid-secret-token":
            raise ValueError("Payment declined: invalid token")
        if random.random() < 0.2:
            raise ConnectionError("Gateway timeout")
        return f"TX-{user_id}-{int(time.time() * 1000)}"


class OrderSystem:
    def __init__(self, storage_path: str) -> None:
        self.storage_path = storage_path
        self.orders: list[Order] = []
        self.gateway = PaymentGateway()

    def load(self) -> None:
        if not os.path.exists(self.storage_path):
            self.orders = []
            return
        with open(self.storage_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.orders = [Order(**item) for item in raw]

    def save(self) -> None:
        with open(self.storage_path, "w", encoding="utf-8") as f:
            json.dump([asdict(o) for o in self.orders], f, ensure_ascii=False, indent=2)

    def authenticate(self, username: str, password: str) -> int:
        users = {"alice": "strong-password", "bob": "qwerty"}
        if username not in users:
            raise PermissionError("Unknown user")
        if users[username] != password:
            raise PermissionError("Bad credentials")
        return 1000 + len(username)

    def validate_order(self, order_id: int, user_id: int, item: str, qty: int, price: float) -> Order:
        if not item or not item.strip():
            raise ValueError("Empty item name")
        if qty <= 0:
            raise ValueError("Quantity must be positive")
        if price <= 0:
            raise ValueError("Price must be positive")
        if qty > 100:
            raise ValueError("Quantity too large")
        if price > 50000:
            raise ValueError("Price exceeds maximum allowed")
        discount = 0.0
        if qty >= 10:
            discount = 0.1
        elif qty >= 5:
            discount = 0.05
        return Order(order_id, user_id, item.strip(), qty, price, discount)

    def create_and_pay(self, user_id: int, item: str, qty: int, price: float, token: str) -> None:
        next_id = (self.orders[-1].order_id + 1) if self.orders else 1
        order = self.validate_order(next_id, user_id, item, qty, price)
        self.orders.append(order)
        self.save()
        print("Order created:", order.order_id, order.total)
        attempts = 0
        while attempts < 3:
            attempts += 1
            try:
                tx = self.gateway.charge(user_id, order.total, token)
                print("Payment OK:", tx)
                return
            except ConnectionError as e:
                print("Retry payment:", e)
                time.sleep(0.1)
        print("Payment failed after retries")
        self.orders.remove(order)
        self.save()

    def print_report(self) -> None:
        total_sum = sum(o.total for o in self.orders)
        print("Orders count:", len(self.orders))
        print("Total revenue:", round(total_sum, 2))
        for o in self.orders:
            print(o.order_id, o.user_id, o.item, o.quantity, o.total)


def main() -> None:
    system = OrderSystem("orders.json")
    system.load()
    user_id = system.authenticate("alice", "strong-password")
    system.create_and_pay(user_id, "Keyboard", 2, 1500.0, "valid-secret-token")
    system.create_and_pay(user_id, "Mouse", 10, 500.0, "valid-secret-token")
    system.print_report()


if __name__ == "__main__":
    main()
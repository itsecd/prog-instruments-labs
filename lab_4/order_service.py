import datetime
import json
import os
from typing import ClassVar


class OrderProcessor:
    DISCOUNT_RATES: ClassVar[dict[str, float]] = {
        "book": 0.05,
        "electronics": 0.15,
    }

    def __init__(self, db_path="orders.json"):
        self.db_path = db_path
        self.admin_password = os.getenv("ADMIN_PASSWORD", "")
        self.total_processed_orders = 0

    def _calculate_total_price(self, items):
        total = 0.0
        for item in items:
            discount = self.DISCOUNT_RATES.get(item.get("type"), 0.0)
            total += item.get("price", 0.0) * (1.0 - discount)
        return round(total, 2)

    def process_order(self, order_data):
        if not order_data or "id" not in order_data or not order_data.get("items"):
            return False

        total_price = self._calculate_total_price(order_data["items"])

        order_record = {
            "order_id": order_data["id"],
            "total": total_price,
            "date": str(datetime.datetime.now()),
        }

        with open(self.db_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(order_record) + "\n")

        print(f"Отправка email покупателю {order_data.get('email')} на сумму {total_price}")

        self.total_processed_orders += 1
        return True

    def delete_all_orders(self, password):
        if (
            self.admin_password
            and password == self.admin_password
            and os.path.exists(self.db_path)
        ):
            os.remove(self.db_path)
            return True
        return False

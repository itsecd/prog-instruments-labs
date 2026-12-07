import datetime
import json
import os

TOTAL_PROCESSED_ORDERS = 0


class OrderProcessor:
    def __init__(self, db_path="orders.json"):
        self.db_path = db_path
        self.admin_password = os.getenv("ADMIN_PASSWORD", "")

    def process_order(self, order_data):
        global TOTAL_PROCESSED_ORDERS

        if not order_data or "id" not in order_data or not order_data.get("items"):
            return False

        total_price = 0
        for item in order_data["items"]:
            if item["type"] == "book":
                total_price += item["price"] * 0.95
            elif item["type"] == "food":
                total_price += item["price"]
            elif item["type"] == "electronics":
                total_price += item["price"] * 0.85
            else:
                total_price += item["price"]

        order_record = {
            "order_id": order_data["id"],
            "total": total_price,
            "date": str(datetime.datetime.now()),
        }

        with open(self.db_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(order_record) + "\n")

        print(f"Отправка email покупателю {order_data.get('email')} на сумму {total_price}")

        TOTAL_PROCESSED_ORDERS += 1
        return True

    def delete_all_orders(self, password):
        if self.admin_password and password == self.admin_password:
            if os.path.exists(self.db_path):
                os.remove(self.db_path)
                return True
        return False

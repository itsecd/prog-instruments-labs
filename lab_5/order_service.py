import datetime
import json
import logging
import os
from typing import ClassVar

logger = logging.getLogger("order_service")


def setup_logging(log_file: str = "lab_5/app.log") -> None:
    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)


class OrderProcessor:
    DISCOUNT_RATES: ClassVar[dict[str, float]] = {
        "book": 0.05,
        "electronics": 0.15,
    }

    def __init__(self, db_path="lab_5/orders.json"):
        self.db_path = db_path
        self.admin_password = os.getenv("ADMIN_PASSWORD", "secret")
        self.total_processed_orders = 0
        logger.debug("Инициализирован OrderProcessor с БД: %s", self.db_path)

    def _calculate_total_price(self, items):
        total = 0.0
        for item in items:
            discount = self.DISCOUNT_RATES.get(item.get("type"), 0.0)
            price = item.get("price", 0.0) * (1.0 - discount)
            total += price
            logger.debug(
                "Позиция '%s': цена=%.2f, скидка=%.2f, итого=%.2f",
                item.get("type"),
                item.get("price", 0.0),
                discount,
                price,
            )
        return round(total, 2)

    def process_order(self, order_data):
        if not order_data or "id" not in order_data or not order_data.get("items"):
            logger.warning("Попытка обработки некорректного заказа: %s", order_data)
            return False

        order_id = order_data["id"]
        logger.info("Начало обработки заказа #%s", order_id)

        total_price = self._calculate_total_price(order_data["items"])

        order_record = {
            "order_id": order_id,
            "total": total_price,
            "date": str(datetime.datetime.now()),
        }

        with open(self.db_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(order_record) + "\n")
        logger.debug("Заказ #%s сохранен в файл %s", order_id, self.db_path)

        logger.info(
            "Отправка email покупателю %s на сумму %.2f",
            order_data.get("email"),
            total_price,
        )

        self.total_processed_orders += 1
        logger.info("Заказ #%s успешно завершен", order_id)
        return True

    def delete_all_orders(self, password):
        if not self.admin_password or password != self.admin_password:
            logger.error(
                "Несанкционированная попытка удаления заказов (неверный пароль)"
            )
            return False

        if os.path.exists(self.db_path):
            os.remove(self.db_path)
            logger.warning(
                "База данных заказов %s была удалена администратором", self.db_path
            )
            return True
        return False


if __name__ == "__main__":
    setup_logging()
    processor = OrderProcessor()

    processor.process_order(
        {
            "id": "101",
            "email": "user@test.com",
            "items": [{"type": "book", "price": 1000}, {"type": "food", "price": 500}],
        }
    )

    processor.process_order({"id": "102", "items": []})
    processor.delete_all_orders("wrong_pass")

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List

MIN_QUALITY = 0
MAX_QUALITY = 50
BACKSTAGE_FIRST_THRESHOLD = 10
BACKSTAGE_SECOND_THRESHOLD = 5


class SpecialItem(str, Enum):
    AGED_BRIE = "Aged Brie"
    BACKSTAGE_PASS = "Backstage passes to a TAFKAL80ETC concert"
    SULFURAS = "Sulfuras, Hand of Ragnaros"


@dataclass
class Item:
    name: str
    sell_in: int
    quality: int

    def __post_init__(self) -> None:
        if self.quality < MIN_QUALITY:
            raise ValueError("Quality cannot be negative")

    def __str__(self) -> str:
        return f"{self.name}, {self.sell_in}, {self.quality}"


class ItemUpdater(ABC):
    """Базовая стратегия ежедневного обновления товара."""

    @staticmethod
    def _increase_quality(item: Item, amount: int = 1) -> None:
        item.quality = min(MAX_QUALITY, item.quality + amount)

    @staticmethod
    def _decrease_quality(item: Item, amount: int = 1) -> None:
        item.quality = max(MIN_QUALITY, item.quality - amount)

    @abstractmethod
    def update(self, item: Item) -> None:
        """Обновляет срок хранения и качество переданного товара."""


class RegularItemUpdater(ItemUpdater):
    def update(self, item: Item) -> None:
        item.sell_in -= 1
        degradation = 2 if item.sell_in < 0 else 1
        self._decrease_quality(item, degradation)


class AgedBrieUpdater(ItemUpdater):
    def update(self, item: Item) -> None:
        item.sell_in -= 1
        appreciation = 2 if item.sell_in < 0 else 1
        self._increase_quality(item, appreciation)


class BackstagePassUpdater(ItemUpdater):
    def update(self, item: Item) -> None:
        if item.sell_in <= 0:
            item.sell_in -= 1
            item.quality = MIN_QUALITY
            return

        bonus = 1
        if item.sell_in <= BACKSTAGE_SECOND_THRESHOLD:
            bonus = 3
        elif item.sell_in <= BACKSTAGE_FIRST_THRESHOLD:
            bonus = 2

        item.sell_in -= 1
        self._increase_quality(item, bonus)


class SulfurasUpdater(ItemUpdater):
    def update(self, item: Item) -> None:
        pass


UPDATERS: Dict[str, ItemUpdater] = {
    SpecialItem.AGED_BRIE: AgedBrieUpdater(),
    SpecialItem.BACKSTAGE_PASS: BackstagePassUpdater(),
    SpecialItem.SULFURAS: SulfurasUpdater(),
}
DEFAULT_UPDATER = RegularItemUpdater()


def update_quality(items: List[Item]) -> None:
    """Обновляет состояние списка товаров с помощью соответствующей стратегии."""
    for item in items:
        updater = UPDATERS.get(item.name, DEFAULT_UPDATER)
        updater.update(item)

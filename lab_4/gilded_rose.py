from dataclasses import dataclass
from enum import Enum
from typing import List

MIN_QUALITY = 0
MAX_QUALITY = 50
BACKSTAGE_FIRST_THRESHOLD = 11
BACKSTAGE_SECOND_THRESHOLD = 6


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


def _increase_quality(item: Item, amount: int = 1) -> None:
    item.quality = min(MAX_QUALITY, item.quality + amount)


def _decrease_quality(item: Item, amount: int = 1) -> None:
    item.quality = max(MIN_QUALITY, item.quality - amount)


def update_quality(items: List[Item]) -> None:
    special_items = {SpecialItem.AGED_BRIE, SpecialItem.BACKSTAGE_PASS}

    for item in items:
        if item.name == SpecialItem.SULFURAS:
            continue

        if item.name not in special_items:
            _decrease_quality(item)
        else:
            _increase_quality(item)
            if item.name == SpecialItem.BACKSTAGE_PASS:
                if item.sell_in < BACKSTAGE_FIRST_THRESHOLD:
                    _increase_quality(item)
                if item.sell_in < BACKSTAGE_SECOND_THRESHOLD:
                    _increase_quality(item)

        item.sell_in -= 1

        if item.sell_in < 0:
            if item.name == SpecialItem.AGED_BRIE:
                _increase_quality(item)
            elif item.name == SpecialItem.BACKSTAGE_PASS:
                item.quality = MIN_QUALITY
            else:
                _decrease_quality(item)

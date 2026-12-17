"""Хранилище товаров: загрузка, сохранение и операции над остатками."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Item:
    """Товар на складе."""

    name: str
    price: float
    qty: int = 0


def load(path: str | Path) -> list[Item]:
    """Загрузить товары из JSON-файла; если файла нет, вернуть пустой список."""
    file = Path(path)
    if not file.exists():
        return []
    with file.open(encoding="utf-8") as f:
        data = json.load(f)
    return [Item(d["name"], d["price"], d["qty"]) for d in data]


def save(path: str | Path, items: list[Item]) -> None:
    """Сохранить товары в JSON-файл."""
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump([asdict(i) for i in items], f, ensure_ascii=False)


def total(items: list[Item]) -> float:
    """Посчитать общую стоимость всех остатков."""
    return sum(i.price * i.qty for i in items)


def find(items: list[Item], name: str) -> Item | None:
    """Найти товар по названию или вернуть None."""
    return next((i for i in items if i.name == name), None)


def add(items: list[Item], name: str, price: float, qty: int) -> list[Item]:
    """Добавить товар или увеличить остаток существующего."""
    item = find(items, name)
    if item is None:
        items.append(Item(name, price, qty))
    else:
        item.qty += qty
    return items


def remove(items: list[Item], name: str, qty: int) -> None:
    """Списать товар со склада.

    Raises:
        KeyError: если товара нет.
        ValueError: если остатка недостаточно.
    """
    item = find(items, name)
    if item is None:
        raise KeyError(name)
    if item.qty < qty:
        msg = f"not enough {name!r}: have {item.qty}, need {qty}"
        raise ValueError(msg)
    item.qty -= qty

from pathlib import Path

import pytest

from inventory.store import Item, add, find, load, remove, save, total


def test_add_new_and_existing() -> None:
    items = add([], "apple", 2.0, 3)
    add(items, "apple", 2.0, 2)
    apple = find(items, "apple")
    assert apple is not None
    assert apple.qty == 5


def test_total() -> None:
    assert total([Item("a", 1.5, 2), Item("b", 2.0, 1)]) == 5.0


def test_remove_too_many() -> None:
    with pytest.raises(ValueError, match="not enough"):
        remove([Item("a", 1.0, 1)], "a", 5)


def test_remove_missing() -> None:
    with pytest.raises(KeyError):
        remove([], "ghost", 1)


def test_save_load(tmp_path: Path) -> None:
    p = str(tmp_path / "d.json")
    save(p, [Item("a", 1.0, 2)])
    assert load(p)[0].qty == 2

"""Точка входа: python -m inventory <add|remove|total> ..."""

from __future__ import annotations

import sys

from inventory.store import add, load, remove, save, total

DATA_FILE = "data.json"


def main(argv: list[str] | None = None) -> None:
    """Разобрать аргументы командной строки и выполнить команду."""
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("usage: add <name> <price> <qty> | remove <name> <qty> | total")
        return

    items = load(DATA_FILE)
    cmd = args[0]
    if cmd == "add":
        add(items, args[1], float(args[2]), int(args[3]))
        save(DATA_FILE, items)
    elif cmd == "remove":
        remove(items, args[1], int(args[2]))
        save(DATA_FILE, items)
    elif cmd == "total":
        print(total(items))
    else:
        print("unknown command")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
import unittest
from gilded_rose import Item, update_quality


class GildedRoseTest(unittest.TestCase):
    def test_foo(self):
        items = [Item("foo", 0, 0)]
        update_quality(items)
        self.assertEqual(items[0].name, "foo")


if __name__ == "__main__":
    unittest.main()

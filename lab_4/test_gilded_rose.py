import unittest
from gilded_rose import Item, update_quality


class TestGildedRose(unittest.TestCase):
    def test_regular_item_before_sell_date(self) -> None:
        items = [Item("Elixir of the Mongoose", 5, 10)]
        update_quality(items)
        self.assertEqual(4, items[0].sell_in)
        self.assertEqual(9, items[0].quality)

    def test_regular_item_after_sell_date_degrades_twice_as_fast(self) -> None:
        items = [Item("Elixir of the Mongoose", 0, 10)]
        update_quality(items)
        self.assertEqual(-1, items[0].sell_in)
        self.assertEqual(8, items[0].quality)

    def test_quality_never_negative(self) -> None:
        items = [Item("Elixir of the Mongoose", 5, 0)]
        update_quality(items)
        self.assertEqual(0, items[0].quality)

    def test_aged_brie_increases_in_quality(self) -> None:
        items = [Item("Aged Brie", 2, 10)]
        update_quality(items)
        self.assertEqual(1, items[0].sell_in)
        self.assertEqual(11, items[0].quality)

    def test_aged_brie_max_quality_50(self) -> None:
        items = [Item("Aged Brie", 2, 50)]
        update_quality(items)
        self.assertEqual(50, items[0].quality)

    def test_sulfuras_never_changes(self) -> None:
        items = [Item("Sulfuras, Hand of Ragnaros", 0, 80)]
        update_quality(items)
        self.assertEqual(0, items[0].sell_in)
        self.assertEqual(80, items[0].quality)

    def test_backstage_passes_increase_by_2_when_10_days_or_less(self) -> None:
        items = [Item("Backstage passes to a TAFKAL80ETC concert", 10, 20)]
        update_quality(items)
        self.assertEqual(9, items[0].sell_in)
        self.assertEqual(22, items[0].quality)

    def test_backstage_passes_increase_by_3_when_5_days_or_less(self) -> None:
        items = [Item("Backstage passes to a TAFKAL80ETC concert", 5, 20)]
        update_quality(items)
        self.assertEqual(4, items[0].sell_in)
        self.assertEqual(23, items[0].quality)

    def test_backstage_passes_drop_to_zero_after_concert(self) -> None:
        items = [Item("Backstage passes to a TAFKAL80ETC concert", 0, 20)]
        update_quality(items)
        self.assertEqual(-1, items[0].sell_in)
        self.assertEqual(0, items[0].quality)


if __name__ == "__main__":
    unittest.main()

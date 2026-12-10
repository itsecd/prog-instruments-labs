# -*- coding: utf-8 -*-

MIN_QUALITY = 0
MAX_QUALITY = 50


class Item:
    def __init__(self, name, sell_in, quality):
        self.name = name
        self.sell_in = sell_in
        self.quality = quality

    def update(self):
        self._age()
        self._update_quality()

    def _age(self):
        self.sell_in -= 1

    def _update_quality(self):
        self._change_quality(-2 if self.sell_in < 0 else -1)

    def _change_quality(self, delta):
        self.quality = max(MIN_QUALITY, min(MAX_QUALITY, self.quality + delta))

    def __repr__(self):
        return "%s, %s, %s" % (self.name, self.sell_in, self.quality)


class AgedBrie(Item):
    def _update_quality(self):
        self._change_quality(2 if self.sell_in < 0 else 1)


class Sulfuras(Item):
    def update(self):
        pass  # легендарный предмет — не меняется


class BackstagePass(Item):
    def _update_quality(self):
        if self.sell_in < 0:
            self.quality = MIN_QUALITY
        elif self.sell_in < 5:
            self._change_quality(3)
        elif self.sell_in < 10:
            self._change_quality(2)
        else:
            self._change_quality(1)


_ITEM_TYPES = {
    "Aged Brie": AgedBrie,
    "Sulfuras, Hand of Ragnaros": Sulfuras,
    "Backstage passes to a TAFKAL80ETC concert": BackstagePass,
}


def create_item(name, sell_in, quality):
    return _ITEM_TYPES.get(name, Item)(name, sell_in, quality)


def update_quality(items):
    for item in items:
        item.update()
    return items
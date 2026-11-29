# -*- coding: utf-8 -*-

AGED_BRIE = "Aged Brie"
SULFURAS = "Sulfuras, Hand of Ragnaros"
BACKSTAGE_PASSES = "Backstage passes to a TAFKAL80ETC concert"

MIN_QUALITY = 0
MAX_QUALITY = 50


class GildedRose(object):
    def __init__(self, items):
        self.items = items

    def _decrease_quality(self, item):
        if item.quality > MIN_QUALITY:
            item.quality -= 1

    def _increase_quality(self, item):
        if item.quality < MAX_QUALITY:
            item.quality += 1

    def update_quality(self):
        for item in self.items:
            if item.name == SULFURAS:
                continue

            if item.name != AGED_BRIE and item.name != BACKSTAGE_PASSES:
                self._decrease_quality(item)
            else:
                self._increase_quality(item)
                if item.name == BACKSTAGE_PASSES:
                    if item.sell_in < 11:
                        self._increase_quality(item)
                    if item.sell_in < 6:
                        self._increase_quality(item)

            item.sell_in = item.sell_in - 1

            if item.sell_in < 0:
                if item.name != AGED_BRIE:
                    if item.name != BACKSTAGE_PASSES:
                        self._decrease_quality(item)
                    else:
                        item.quality = 0
                else:
                    self._increase_quality(item)


class Item:
    def __init__(self, name, sell_in, quality):
        self.name = name
        self.sell_in = sell_in
        self.quality = quality

    def __repr__(self):
        return "%s, %s, %s" % (self.name, self.sell_in, self.quality)
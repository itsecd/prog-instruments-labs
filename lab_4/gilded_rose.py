# -*- coding: utf-8 -*-

AGED_BRIE = "Aged Brie"
SULFURAS = "Sulfuras, Hand of Ragnaros"
BACKSTAGE_PASSES = "Backstage passes to a TAFKAL80ETC concert"

MIN_QUALITY = 0
MAX_QUALITY = 50

BACKSTAGE_FIRST_THRESHOLD = 11
BACKSTAGE_SECOND_THRESHOLD = 6


class GildedRose(object):
    def __init__(self, items):
        self.items = items

    def _decrease_quality(self, item):
        if item.quality > MIN_QUALITY:
            item.quality -= 1

    def _increase_quality(self, item):
        if item.quality < MAX_QUALITY:
            item.quality += 1

    def _update_normal_item(self, item):
        self._decrease_quality(item)
        item.sell_in -= 1
        if item.sell_in < 0:
            self._decrease_quality(item)

    def _update_aged_brie(self, item):
        self._increase_quality(item)
        item.sell_in -= 1
        if item.sell_in < 0:
            self._increase_quality(item)

    def _update_backstage_passes(self, item):
        self._increase_quality(item)
        if item.sell_in < BACKSTAGE_FIRST_THRESHOLD:
            self._increase_quality(item)
        if item.sell_in < BACKSTAGE_SECOND_THRESHOLD:
            self._increase_quality(item)
        item.sell_in -= 1
        if item.sell_in < 0:
            item.quality = 0

    def update_quality(self):
        for item in self.items:
            if item.name == SULFURAS:
                continue

            if item.name == AGED_BRIE:
                self._update_aged_brie(item)
            elif item.name == BACKSTAGE_PASSES:
                self._update_backstage_passes(item)
            else:
                self._update_normal_item(item)


class Item:
    def __init__(self, name, sell_in, quality):
        self.name = name
        self.sell_in = sell_in
        self.quality = quality

    def __repr__(self):
        return "%s, %s, %s" % (self.name, self.sell_in, self.quality)
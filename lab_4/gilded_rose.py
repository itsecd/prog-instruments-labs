# -*- coding: utf-8 -*-

MIN_QUALITY = 0
MAX_QUALITY = 50

AGED_BRIE = "Aged Brie"
SULFURAS = "Sulfuras, Hand of Ragnaros"
BACKSTAGE = "Backstage passes to a TAFKAL80ETC concert"

BACKSTAGE_THRESHOLD_10 = 10
BACKSTAGE_THRESHOLD_5 = 5


def _change_quality(item, delta):
    """Изменяет качество в пределах [MIN_QUALITY, MAX_QUALITY]."""
    item.quality = max(MIN_QUALITY, min(MAX_QUALITY, item.quality + delta))


def update_quality(items):
    for item in items:
        if item.name != AGED_BRIE and item.name != BACKSTAGE:
            if item.quality > MIN_QUALITY:
                if item.name != SULFURAS:
                    _change_quality(item, -1)
        else:
            _change_quality(item, +1)
            if item.name == BACKSTAGE:
                if item.sell_in < BACKSTAGE_THRESHOLD_10 + 1:
                    _change_quality(item, +1)
                if item.sell_in < BACKSTAGE_THRESHOLD_5 + 1:
                    _change_quality(item, +1)
        if item.name != SULFURAS:
            item.sell_in = item.sell_in - 1
        if item.sell_in < 0:
            if item.name != AGED_BRIE:
                if item.name != BACKSTAGE:
                    if item.name != SULFURAS:
                        _change_quality(item, -1)
                else:
                    item.quality = MIN_QUALITY
            else:
                _change_quality(item, +1)
    return items


class Item:
    def __init__(self, name, sell_in, quality):
        self.name = name
        self.sell_in = sell_in
        self.quality = quality

    def __repr__(self):
        return "%s, %s, %s" % (self.name, self.sell_in, self.quality)

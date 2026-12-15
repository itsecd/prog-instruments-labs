# Code Review: Gilded Rose Refactoring Kata

**Исходный код:** https://github.com/emilybache/GildedRose-Refactoring-Kata/blob/main/python/gilded_rose.py

**Файл под ревью:** `gilded_rose.py`

**ФИО**: Каргина Ирина Сергеевна

**Номер группы**: 6313-100503D

**Номер лабораторной**: 2

**Комментарий 1. Архитектура и дизайн GildedRose.update_quality**

*Проблема (архитектура / дизайн, нарушение SOLID — SRP и OCP, комбинаторный взрыв).*

Метод update_quality одновременно отвечает за правила для всех типов товаров и их комбинаций. При добавлении нового типа товара придётся расширять цепочку вложенных условий, что нарушает принцип открытости/закрытости (OCP) и ведёт к комбинаторному взрыву условий.

*Предложение.*

Кажется, здесь было бы уместно вынести правила обновления для каждого типа товара в отдельные классы-стратегии (полиморфизм). Например:

```python
class ItemUpdater:
    def update(self, item: Item) -> None:
        raise NotImplementedError


class NormalUpdater(ItemUpdater):
    def update(self, item: Item) -> None:
        item.sell_in -= 1
        item.quality = max(0, item.quality - (1 if item.sell_in >= 0 else 2))


class AgedBrieUpdater(ItemUpdater):
    def update(self, item: Item) -> None:
        item.sell_in -= 1
        item.quality = min(50, item.quality + 1)


class BackstagePassUpdater(ItemUpdater):
    def update(self, item: Item) -> None:
        item.sell_in -= 1
        if item.sell_in < 0:
            item.quality = 0
        elif item.sell_in < 5:
            item.quality = min(50, item.quality + 3)
        elif item.sell_in < 10:
            item.quality = min(50, item.quality + 2)
        else:
            item.quality = min(50, item.quality + 1)


class SulfurasUpdater(ItemUpdater):
    def update(self, item: Item) -> None:
        pass
```

Тогда GildedRose.update_quality сводится к выбору стратегии по типу товара:

```python
UPDATERS: dict[str, ItemUpdater] = {
    "Aged Brie": AgedBrieUpdater(),
    "Backstage passes to a TAFKAL80ETC concert": BackstagePassUpdater(),
    "Sulfuras, Hand of Ragnaros": SulfurasUpdater(),
}

def update_quality(self) -> None:
    for item in self.items:
        updater = UPDATERS.get(item.name, NormalUpdater())
        updater.update(item)
```

**Комментарий 2. Цикломатическая сложность и глубокая вложенность**

*Проблема (неоправданная цикломатическая сложность, читаемость).*

В update_quality вложенность достигает 5–6 уровней (for → if → else → if → if → if). Метод трудно читать и сопровождать, высок риск ошибок при изменении условий.

*Предложение.*

Можно рассмотреть применение «ранних выходов» (guard clauses / continue) для исключения Sulfuras в начале итерации, а также вынос логики в отдельные небольшие функции. Например:

```python
def update_quality(self) -> None:
    for item in self.items:
        if item.name == "Sulfuras, Hand of Ragnaros":
            continue
        # далее только 3-4 уровня, а лучше — делегировать в updater.update(item)
```

**Комментарий 3. Дублирование логики (DRY) и повторяющиеся проверки**

*Проблема (нарушение DRY, дублирование кода, запах кода).*

Логика увеличения качества для Backstage passes продублирована несколько раз:

```python
if item.quality < 50:
    item.quality = item.quality + 1
    if item.name == "Backstage passes to a TAFKAL80ETC concert":
        if item.sell_in < 11:
            if item.quality < 50:
                item.quality = item.quality + 1
        if item.sell_in < 6:
            if item.quality < 50:
                item.quality = item.quality + 1
```

Проверка item.quality < 50 повторяется на каждом уровне, а также дублируется для item.name != "Aged Brie" и item.name != "Backstage passes..." в разных ветках.

*Предложение.*

Кажется, здесь было бы уместно ввести вспомогательную функцию для изменения качества с учётом границ [0, 50]:

```python
def _change_quality(item: Item, delta: int) -> None:
    item.quality = max(0, min(50, item.quality + delta))
```

И для Backstage passes считать приращение один раз:

```python
delta = 1
if item.sell_in < 10:
    delta += 1
if item.sell_in < 5:
    delta += 1
_change_quality(item, delta)
```

**Комментарий 4. Избыточное и неочевидное выражение сброса качества**

*Проблема (читаемость, избыточность / потенциальная логическая ошибка).*

Фрагмент:

```python
else:
    item.quality = item.quality - item.quality
```

выглядит запутанно: по смыслу это обнуление качества (item.quality = 0). Такая запись требует лишнего мысленного усилия при чтении и может быть воспринята как опечатка.

*Предложение.*

В проекте обычно принято писать явно:

```python
else:
    item.quality = 0
```

**Комментарий 5. Дублирование проверки Sulfuras и «прыгающие» условия**

*Проблема (дублирование условий, нарушение декомпозиции).*

Проверка item.name != "Sulfuras, Hand of Ragnaros" встречается трижды в разных местах метода:

при уменьшении качества;

при изменении sell_in;

при обработке sell_in < 0.

Кроме того, отрицательные условия («не Aged Brie», «не Backstage», «не Sulfuras») затрудняют понимание логики.

*Предложение.*

Можно вынести проверку Sulfuras в начало цикла (continue) и перейти к позитивным условиям через match/case (Python 3.10+) или отдельные ветки по типу товара. Это уменьшит дублирование и сделает намерение явным.

**Комментарий 6. Магические строки и именование**

*Проблема (нарушение стандартов кодирования, magic strings, читаемость).*

Названия товаров "Aged Brie", "Backstage passes to a TAFKAL80ETC concert", "Sulfuras, Hand of Ragnaros" захардкожены в нескольких местах. При опечатке в одной из строк логика молча сломается.

*Предложение.*

Кажется, здесь уместно ввести константы или Enum:

```python
from enum import Enum

class ItemType(str, Enum):
    AGED_BRIE = "Aged Brie"
    BACKSTAGE = "Backstage passes to a TAFKAL80ETC concert"
    SULFURAS = "Sulfuras, Hand of Ragnaros"
```

Тогда условия станут самодокументируемыми:

```python
if item.name == ItemType.BACKSTAGE:
```

**Комментарий 7. Анемичная модель Item и инкапсуляция**

*Проблема (дизайн / ООП, инкапсуляция, валидация инвариантов).*

Класс Item хранит публичные поля name, sell_in, quality, а изменение quality происходит напрямую из GildedRose. Из-за этого инварианты (0 <= quality <= 50, ограничения для Sulfuras) не контролируются в самом объекте и могут нарушаться из любого места.

*Предложение.*

Как вариант — инкапсулировать изменение качества в методы Item или сделать модель данных через @dataclass с методами изменения:

```python
from dataclasses import dataclass

@dataclass
class Item:
    name: str
    sell_in: int
    quality: int

    def change_quality(self, delta: int) -> None:
        self.quality = max(0, min(50, self.quality + delta))
```

Это также упростит тестирование и снизит связность.

**Комментарий 8. Форматирование __repr__ и аннотации типов nit:**

*Проблема (nit: стандарты кодирования, стиль).*

В Item.__repr__ используется старый %-формат:

```python
return "%s, %s, %s" % (self.name, self.sell_in, self.quality)
```

В современном Python обычно предпочитают f-строки, а также явные аннотации типов для аргументов и возвращаемых значений.

*Предложение.*

Можно оформить так:

```python
def __repr__(self) -> str:
    return f"{self.name}, {self.sell_in}, {self.quality}"
```

**Комментарий 9. Тестируемость и граничные случаи**

*Проблема (отсутствие/недостаточность модульных тестов, потенциальные логические ошибки на границах).*

В представленном фрагменте нет тестов, а логика сильно зависит от граничных значений (sell_in < 11, sell_in < 6, sell_in < 0, quality < 50). Без тестов легко пропустить регрессию при рефакторинге.

*Предложение.*

Кажется, стоит добавить параметризованные unit-тесты на граничные случаи (sell_in = 11, 10, 6, 5, 0, -1; quality = 0, 49, 50; все 4 типа товаров). Это зафиксирует текущее поведение перед рефакторингом и позволит безопасно вносить изменения.

















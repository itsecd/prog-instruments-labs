# Лабораторная работа №2: Code review

**Дисциплина:** Технологии и методы программирования
**Объект ревью:** `orders.py`, скрипт обработки заказов (Python 3)
**Вариант сдачи:** 1, ревью в виде документа на статичную версию кода

---

## 1. Код на ревью

```python
 1  import json, os, sys
 2  import requests
 3
 4  API_KEY = "sk-live-12345abcdef"
 5  orders = []
 6
 7  def proc(d, t, f=False):
 8      global orders
 9      r = []
10      for i in range(len(d)):
11          if d[i]['status'] == 'new':
12              if d[i]['type'] == 'a':
13                  p = d[i]['price'] * 0.9
14              elif d[i]['type'] == 'b':
15                  p = d[i]['price'] * 0.8
16              elif d[i]['type'] == 'c':
17                  p = d[i]['price'] * 0.7
18              else:
19                  p = d[i]['price']
20              if t == 'rub':
21                  p = p
22              elif t == 'usd':
23                  p = p / 90
24              elif t == 'eur':
25                  p = p / 100
26              r.append({'id': d[i]['id'], 'price': p})
27              orders.append(d[i])
28      if f:
29          try:
30              resp = requests.post("http://api.shop.com/orders?key=" + API_KEY, data=json.dumps(r))
31              print(resp.text)
32          except:
33              pass
34      return r
35
36  def load(path):
37      f = open(path)
38      data = json.load(f)
39      return data
40
41  def main():
42      d = load(sys.argv[1])
43      res = proc(d, sys.argv[2], True)
44      for i in range(len(res)):
45          print(str(res[i]['id']) + ': ' + str(res[i]['price']))
46  main()
```

Скрипт читает JSON со списком заказов, применяет скидку по типу заказа, конвертирует цену в валюту, при необходимости отправляет результат на внешний API и печатает итог.

---

## 2. Сводка

| Критичность | Кол-во | Кратко |
|---|---|---|
|  Blocker (безопасность / корректность) | 4 | захардкоженный ключ, HTTP вместо HTTPS и ключ в URL, голый `except: pass`, float для денег |
|  Major (архитектура, SOLID/DRY) | 5 | нарушение SRP, глобальное состояние, дублирование, магические числа, неизвестная валюта |
|  Minor (читаемость, стиль) | 6 | имена, `range(len())`, мёртвый код, отсутствие `__main__`, нет типов и docstring, `print` |

**Общий вывод:** *Request changes*. Код работает на «счастливом пути», но содержит критические проблемы безопасности и надёжности, а функция `proc` совмещает как минимум четыре ответственности. Ниже каждый комментарий содержит тип проблемы и предложение по исправлению.

---

## 3. Комментарии по коду

###  Blocker

#### Строка 4: секрет в исходном коде
**Проблема:** уязвимость (CWE-798, Hard-coded credentials). Ключ попадёт в историю git, и удалить его оттуда уже сложно. Любой, кто видит репозиторий, получает доступ к API.
**Решение:** читать ключ из переменной окружения, а скомпрометированный ключ перевыпустить.

```python
import os

API_KEY = os.environ["SHOP_API_KEY"]  # падаем сразу, если ключ не задан
```

#### Строка 30: небезопасная передача ключа + отсутствие таймаута
**Проблемы:**
1. `http://` передаёт данные и ключ открытым текстом (MITM).
2. Ключ в query-строке попадает в логи прокси и сервера, а в заголовке он бы не попал. Правильнее `Authorization`.
3. Нет `timeout`: при зависании сервера скрипт зависнет навсегда (`requests` по умолчанию ждёт бесконечно).
4. `data=json.dumps(r)` не выставляет `Content-Type: application/json`. Для этого есть параметр `json=`.
5. Не проверяется статус ответа (`4xx/5xx` пройдут как успех).

**Решение:**
```python
response = requests.post(
    "https://api.shop.com/orders",
    json=payload,
    headers={"Authorization": f"Bearer {api_key}"},
    timeout=10,
)
response.raise_for_status()
```

#### Строки 32–33: `except: pass`
**Проблема:** anti-pattern «проглоченное исключение». Голый `except` ловит даже `KeyboardInterrupt` и `SystemExit`. Ошибка отправки скрывается, и пользователь считает, что заказы ушли. Это ошибка обработки ошибок и проблема надёжности.
**Решение:** ловить конкретные исключения, логировать и пробрасывать дальше (или явно сообщать вызывающему коду).

```python
try:
    response = requests.post(...)
    response.raise_for_status()
except requests.RequestException:
    logger.exception("Не удалось отправить заказы")
    raise
```

#### Строки 13–17, 23, 25: `float` для денежных значений
**Проблема:** ошибка точности вычислений. Например, `0.1 * 3 != 0.3`, а деление на курс даёт «хвосты» вроде `11.111111111111111`. В финансовых расчётах накапливается погрешность.
**Решение:** использовать `decimal.Decimal` и явное округление до копеек/центов.

```python
from decimal import Decimal, ROUND_HALF_UP

price = Decimal(str(order["price"]))
result = (price * discount).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
```

---

###  Major

#### Строки 7–34: функция `proc` нарушает SRP (SOLID: S)
**Проблема:** одна функция одновременно:
1. фильтрует заказы,
2. считает скидку,
3. конвертирует валюту,
4. меняет глобальное состояние,
5. делает сетевой запрос,
6. печатает в консоль.

Это «God function»: её невозможно протестировать без сети, а изменение курса или скидки требует правки сетевого кода. Вложенность до 3 уровней повышает цикломатическую сложность.
**Решение:** разбить на небольшие чистые функции.

```python
def apply_discount(price: Decimal, order_type: str) -> Decimal: ...
def convert_currency(price: Decimal, currency: str) -> Decimal: ...
def process_orders(orders: list[dict], currency: str) -> list[dict]: ...
def send_orders(payload: list[dict], api_key: str) -> None: ...
```

#### Строки 5, 8, 27: глобальное изменяемое состояние
**Проблема:** `orders` и `global orders`: скрытая связь между вызовами, побочный эффект. При повторном вызове `proc` список растёт, при многопоточности возможна гонка. Более того, `orders` нигде не читается, то есть это ещё и **мёртвый код** (YAGNI).
**Решение:** удалить глобальную переменную. Если накопление нужно, возвращать значение или передавать коллекцию параметром.

#### Строки 12–19, 20–25: ветвление `if/elif` и дублирование (DRY, нарушение OCP)
**Проблема:** одна и та же формула `d[i]['price'] * k` повторена 4 раза, `d[i]` читается многократно. Для нового типа заказа или валюты придётся править функцию (нарушение Open/Closed). Растёт цикломатическая сложность.
**Решение:** табличное задание правил (data-driven вместо цепочек `if`).

```python
DISCOUNTS = {"a": Decimal("0.9"), "b": Decimal("0.8"), "c": Decimal("0.7")}
RATES = {"rub": Decimal(1), "usd": Decimal(90), "eur": Decimal(100)}

price = order["price"] * DISCOUNTS.get(order["type"], Decimal(1))
price = price / RATES[currency]
```

#### Строки 13–25: магические числа
**Проблема:** `0.9`, `0.8`, `0.7`, `90`, `100` без пояснения, что это скидки и курсы. Курсы валют вообще не должны быть зашиты в код, они меняются.
**Решение:** именованные константы (см. выше), а курсы получать из конфигурации или сервиса курсов.

#### Строки 20–25: неизвестная валюта обрабатывается молча
**Проблема:** ошибка логики. Если `t == "gbp"`, ни одна ветка не сработает, и цена останется в рублях, но будет выдана как цена в GBP. Это тихая порча данных.
**Решение:** fail fast: `RATES[currency]` бросит `KeyError`, либо явная проверка.

```python
if currency not in RATES:
    raise ValueError(f"Неподдерживаемая валюта: {currency}")
```

---

###  Minor

#### Строка 1: `import json, os, sys` + неиспользуемый `os`
**Проблема:** нарушение PEP 8 (один импорт на строку) и **мёртвый код** (`os` не используется).
**Решение:** разнести импорты; если ключ читается из окружения (см. выше), `os` станет использоваться.

#### Строки 7, 9–10, 42–43: непонятные имена (`proc`, `d`, `t`, `f`, `r`, `p`, `i`, `res`)
**Проблема:** нарушение PEP 8 и читаемости. Чтобы понять, что такое `f`, нужно дойти до строки 28.
**Решение:** осмысленные имена.

| Было | Стало |
|---|---|
| `proc` | `process_orders` |
| `d` | `orders` |
| `t` | `currency` |
| `f` | `send_to_api` |
| `r` | `processed` |
| `p` | `price` |

Флаг-параметр `f=False`, меняющий поведение функции, сам по себе code smell (*flag argument*). Лучше две разные функции: обработка и отправка.

#### Строки 10, 44: `for i in range(len(...))`
**Проблема:** не-pythonic итерация по индексу, шум из `d[i]`.
**Решение:**
```python
for order in orders:
    ...
for item in result:
    print(f"{item['id']}: {item['price']}")
```

#### Строки 20–21: `p = p`
**Проблема:** мёртвый код (no-op, самоприсваивание).
**Решение:** удалить ветку. При словарной схеме курсов она превращается в `RATES["rub"] = 1`.

#### Строки 36–39: файл не закрывается, не указана кодировка
**Проблема:** утечка файлового дескриптора (особенно при исключении в `json.load`), зависимость от кодировки по умолчанию ОС. Переменная `data` лишняя.
**Решение:**
```python
def load_orders(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        return json.load(file)
```

#### Строка 46: `main()` вызывается при импорте; `sys.argv` без проверки
**Проблема:** модуль нельзя импортировать (например, в тестах) без запуска программы. Если аргументы не переданы, будет невнятный `IndexError`.
**Решение:** `if __name__ == "__main__":` и `argparse`.

```python
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("currency", choices=RATES)
    parser.add_argument("--send", action="store_true")
    return parser.parse_args()

if __name__ == "__main__":
    main()
```

#### Общее: нет типов, docstring, логирования, тестов
**Проблема:** нет аннотаций типов и документации; `print(resp.text)` вместо `logging`; нет юнит-тестов. Отсутствует валидация входных данных: при отсутствии ключа `price` или `status` будет `KeyError` без контекста.
**Решение:** добавить type hints и docstring, заменить `print` на `logging`, покрыть чистые функции тестами (`pytest`).

---

## 4. Предлагаемая версия после рефакторинга

```python
"""Обработка заказов: скидки, конвертация валют, отправка в API."""
import argparse
import json
import logging
import os
from decimal import Decimal, ROUND_HALF_UP

import requests

logger = logging.getLogger(__name__)

API_URL = "https://api.shop.com/orders"
REQUEST_TIMEOUT_SEC = 10

DISCOUNTS = {"a": Decimal("0.9"), "b": Decimal("0.8"), "c": Decimal("0.7")}
RATES = {"rub": Decimal("1"), "usd": Decimal("90"), "eur": Decimal("100")}
CENT = Decimal("0.01")


def load_orders(path: str) -> list[dict]:
    """Читает список заказов из JSON-файла."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def calculate_price(order: dict, currency: str) -> Decimal:
    """Цена заказа со скидкой по типу, в заданной валюте."""
    if currency not in RATES:
        raise ValueError(f"Неподдерживаемая валюта: {currency}")
    price = Decimal(str(order["price"]))
    price *= DISCOUNTS.get(order["type"], Decimal("1"))
    return (price / RATES[currency]).quantize(CENT, rounding=ROUND_HALF_UP)


def process_orders(orders: list[dict], currency: str) -> list[dict]:
    """Возвращает [{'id', 'price'}] для заказов со статусом 'new'."""
    return [
        {"id": order["id"], "price": str(calculate_price(order, currency))}
        for order in orders
        if order["status"] == "new"
    ]


def send_orders(payload: list[dict], api_key: str) -> None:
    """Отправляет обработанные заказы во внешний API."""
    response = requests.post(
        API_URL,
        json=payload,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=REQUEST_TIMEOUT_SEC,
    )
    response.raise_for_status()
    logger.info("Отправлено заказов: %d", len(payload))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="JSON-файл с заказами")
    parser.add_argument("currency", choices=sorted(RATES))
    parser.add_argument("--send", action="store_true", help="отправить в API")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    result = process_orders(load_orders(args.path), args.currency)
    for item in result:
        print(f"{item['id']}: {item['price']}")
    if args.send:
        send_orders(result, os.environ["SHOP_API_KEY"])


if __name__ == "__main__":
    main()
```

**Что улучшилось:**
- секрет вынесен из кода, соединение по HTTPS, есть таймаут и проверка статуса;
- исключения не глотаются;
- деньги считаются в `Decimal`;
- функции маленькие, чистые и тестируемые (SRP), нет глобального состояния;
- правила скидок и курсов заданы данными, а не цепочками `if` (DRY, OCP);
- неизвестная валюта даёт явную ошибку, мёртвый код удалён, есть типы и docstring.

---


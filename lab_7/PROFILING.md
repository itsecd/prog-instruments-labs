# Профайлинг и оптимизация производительности — Order Analytics Engine

## Описание исходного кода

`app_original.py` — учебный аналитический движок заказов: находит дубликаты `order_id`,
считает выручку по клиентам и регионам, помечает заказы клиентов из watchlist,
строит топ-10 тратящих клиентов и формирует текстовый отчёт.
В исходной версии намеренно заложены типичные анти-паттерны производительности:

1. `find_duplicate_orders` — O(n²) вложенный цикл.
2. `revenue_per_customer` — O(c × n) повторное сканирование всего списка заказов для каждого клиента.
3. `flag_watchlist_orders` — O(k) проверка вхождения в список вместо множества.
4. `top_spenders` — пересортировка списка при каждой вставке (O(n log n) на итерацию).
5. `build_report` — квадратичная конкатенация строк через `+=` в цикле.

Данные генерируются `data_generator.py` с фиксированным seed для воспроизводимости.

## Профайлинг «ДО» (`profiling/profile_before.txt`)

Запуск: `python profiling/profile_original.py 2000`

Профайлер `cProfile` показал (n_orders = 2000, общее время **3.445 с**):

| Функция | cumtime, с | Доля |
|---|---:|---:|
| `find_duplicate_orders` | 2.287 | 66.4% |
| `revenue_per_customer` | 0.624 | 18.1% |
| `top_spenders` (вкл. `sort` и lambda) | 0.484 | 14.1% |
| остальное (`generate_orders` и др.) | 0.050 | ~1.4% |

Узкие места подтверждены профайлером: ~98.6% времени уходит на три функции.

## Оптимизация

В `app_optimized.py` исправлены все 5 bottlenecks:

- `find_duplicate_orders`: `collections.Counter` — O(n).
- `revenue_per_customer`: один проход с накоплением в `dict` — O(n).
- `flag_watchlist_orders`: `watchlist` приводится к `set` — O(1) на проверку.
- `top_spenders`: одна сортировка `sorted(...)` в конце — O(c log c).
- `build_report`: сбор строк в `list` и `"".join(lines)` — O(n).

## Профайлинг «ПОСЛЕ» (`profiling/profile_after.txt`)

Запуск: `python profiling/profile_optimized.py 2000`

Общее время: **0.046 с** (ускорение ~**75×**).
Основное время (0.040 с из 0.046) теперь уходит на `generate_orders` — генерацию данных,
а не на аналитику.

## Сравнение производительности «ДО / ПОСЛЕ» (`profiling/benchmark.py`)

| n_orders | original, с | optimized, с | speedup |
|---:|---:|---:|---:|
| 2000 | 1.0005 | 0.0136 | **73.4×** |
| 8000 | 15.9895 | 0.0407 | **392.6×** |

## Проверка эквивалентности

`tests/test_equivalence.py` сравнивает результаты `app_original.run()` и `app_optimized.run()`
для n = 100, 500, 1000 по всем полям (`duplicates`, `customer_revenue`, `region_revenue`,
`flagged`, `top_n`, `report`). Все проверки проходят: оптимизация не изменила поведение.

## Как воспроизвести

```bash
python profiling/profile_original.py 2000
python profiling/profile_optimized.py 2000
python profiling/benchmark.py 2000 8000
python tests/test_equivalence.py
# Лабораторная работа №4: Рефакторинг (Yahtzee Kata)

## Исходный проект

- **Название:** Yahtzee-Refactoring-Kata (Python)
- **Ссылка:** https://github.com/marcoemrich/Refactoring-Katas/tree/master/Yahtzee/python
- **Исходный размер:** `yahtzee.py` — 230 строк, `test_yahtzee.py` — 15 модульных тестов.
- **Итоговый размер:** `yahtzee.py` — 126 строк (с аннотациями типов и докстрингами), все 15 исходных + новые тесты проходят.

## История коммитов (поэтапный рефакторинг)

1. `feat(lab_4): add original Yahtzee kata and unit tests` — сохранён исходный код без изменений и проверено прохождение всех 15 тестов.
2. `refactor(lab_4): eliminate duplication in number scoring categories (ones..sixes)` — выделен helper `_sum_matching(dice, target)`, упрощены `chance`, `ones`, `twos`, `threes`, `fours`, `fives`, `sixes`.
3. `refactor(lab_4): replace manual tally arrays with Counter and simplify combinations` — все ручные массивы подсчёта `[0] * 6` заменены на `collections.Counter`, вынесены константы очков и стрейтов (`YAHTZEE_SCORE`, `SMALL_STRAIGHT`, `LARGE_STRAIGHT`, и др.).
4. `refactor(lab_4): add type annotations, snake_case aliases, docstrings, and REFACTORING.md` — добавлен общий helper `_score_exact_count`, полная типизация, докстринги, PEP 8 алиасы `small_straight`, `large_straight`, `full_house` (с сохранением обратной совместимости с `smallStraight`, `largeStraight`, `fullHouse`) и дополнительные тесты.

## Устранённые code smells

| Code smell | Было | Стало |
|---|---|---|
| **Duplicate Code** | Почти идентичные цепочки `if (d1 == N)` и циклы `tallies[d - 1] += 1` в 10+ методах | Общие методы `_sum_matching`, `_score_exact_count` и `collections.Counter` |
| **Magic Numbers** | Разбросанные по коду `50`, `15`, `20`, индексы `0..5` | Именованные константы (`YAHTZEE_SCORE`, `SMALL_STRAIGHT_SCORE`, `LARGE_STRAIGHT_SCORE`, `SMALL_STRAIGHT`, `LARGE_STRAIGHT`) |
| **Primitive / C-style Arrays** | Ручное индексирование `counts[die - 1] += 1` (падает на невалидных значениях) | `Counter` и `frozenset` |
| **Long Method** | Громоздкий `fullHouse` на 30 строк с двумя циклами и 6 переменными | Лаконичная реализация в 4 строки |
| **Dead / Redundant Variables** | `tallies = []` сразу перезаписывалось, лишнее `i = 0`, `at = 0` | Удалены |
| **Naming Conventions** | `camelCase`-методы (`smallStraight`, `largeStraight`, `fullHouse`), параметры `_1`, `_2`, `_5` | PEP 8 `snake_case`-методы (с алиасами для совместимости) и понятные имена `d1..d5` |
| **Missing Types & Docs** | Ни одной аннотации типов и ни одного docstring | Полная типизация и docstrings |

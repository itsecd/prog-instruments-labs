# Лабораторная работа №4: Рефакторинг (Yahtzee)

**Исходный код:** https://github.com/marcoemrich/Refactoring-Katas/tree/master/Yahtzee/python  
**Файлы:** `lab_4/yahtzee.py`, `lab_4/test_yahtzee.py`

## Что было сделано

Рефакторинг выполнен серией атомарных коммитов:

1. `lab4: add original yahtzee code and tests` — добавлен исходный код и исходные тесты (baseline).
2. `refactor: unify API to static methods accepting Sequence` — унификация API.
3. `refactor: simplify scoring with Counter and docstrings` — упрощение логики и документация.
4. `test: add dice validation and parametrized edge-case tests` — валидация входных данных и новые тесты.
5. `docs: add lab4 README with refactoring summary` — этот файл.

## Устранённые code smells и улучшения

### Архитектура и API
- **Непоследовательный интерфейс**: часть методов была `@staticmethod` с 5 аргументами (`ones`, `twos`, ...), часть — instance-методами (`fours`, `fives`, `sixes`), а `yahtzee` принимал список.  
  → Все методы приведены к единому виду: `@staticmethod`, принимают `Sequence[int]`.
- **Ненужное состояние объекта**: класс `Yahtzee` больше не требует `__init__` с ручным заполнением `self.dice = [0]*5; self.dice[0] = d1; ...`.  
  → Класс стал stateless-набором функций подсчёта очков.
- **Нарушение PEP 8 в именовании**: `smallStraight`, `largeStraight`, `fullHouse`, `score_pair`.  
  → Переименованы в `small_straight`, `large_straight`, `full_house`, `score_pair` и т.д.

### Дублирование (DRY)
- Подсчёт выпавших граней вручную (`counts[d1-1] += 1` пять раз) дублировался в `yahtzee`, `score_pair`, `two_pair`, `three_of_a_kind`, `four_of_a_kind`, `smallStraight`, `largeStraight`, `fullHouse`.  
  → Вынесены хелперы `_counts(dice)` (через `collections.Counter`) и `_score_number(dice, number)`.
- Шесть почти одинаковых методов `ones`…`sixes` с пятью `if` каждый.  
  → Сведены к трём строкам через `_score_number`.

### Мёртвый код и шум
- В `fullHouse`: `tallies = []` сразу перезаписывалось `tallies = [0]*6`.
- В `fives`: `i = 0` перед `for i in range(...)`.
- В `score_pair`: `at = 0` перед `for at in range(...)`.
- В `fullHouse`: флаги `_2`, `_3`, `_2_at`, `_3_at` и два отдельных цикла.  
  → Удалены лишние присваивания, логика переписана через `Counter`.

### Именование и перекрытие встроенных имён
- `_5` в `__init__` → `d5` (в новой версии неактуально, т.к. `__init__` удалён).
- `sum = 0` перекрывало встроенную `sum()`.  
  → Убрано, используется встроенная `sum`.
- Неинформативные `s`, `t`, `at`, `i`, `_2_at`, `_3_at` заменены на осмысленные имена.

### Упрощение логики
- `score_pair`, `two_pair`, `three_of_a_kind`, `four_of_a_kind` перебирали индексы с `6-i-1` и вручную считали очки.  
  → Перебор по граням 1..6, использование `Counter`.
- `smallStraight` / `largeStraight`: пять условий `tallies[k] == 1`.  
  → `all(counts[face] == 1 for face in range(...))`.
- `fullHouse`: два цикла + флаги.  
  → Один проход по `Counter.items()`, проверка `len(pairs) == 1 and len(threes) == 1`.

### Валидация
- Отсутствовала проверка, что передано ровно 5 костей и значения в диапазоне 1..6.  
  → Добавлен `_validate_dice`, вызывается из `_counts`, `_score_number`, `chance`. При неверных данных — `ValueError`.

### Документация
- Не было docstrings и аннотаций типов.  
  → Добавлены docstrings к публичным методам и хелперам, аннотации `Sequence[int]`, `Counter[int]`, `int`/`None`.

### Тесты
- Опечатка в исходном тесте `test_four_of_a_knd`: внутри вызывался `three_of_a_kind`, а не `four_of_a_kind`.  
  → Тест исправлен (`test_four_of_a_kind`, правильный вызов).
- Все исходные тесты переписаны под новый API (`Sequence[int]` вместо пяти позиционных аргументов / `__init__`).
- Добавлены параметризованные тесты (`@pytest.mark.parametrize`) для:
  - подсчёта очков по числам 1–6;
  - `small_straight`, `large_straight`, `full_house`, `yahtzee`;
  - валидации (неверная длина списка, значения вне 1..6) через `pytest.raises`.

## Проверка

```bash
pytest lab_4 -v
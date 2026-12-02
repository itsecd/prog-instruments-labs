# Лабораторная работа №7 — Профилирование и оптимизация

**Тема:** подсчёт побед игроков в теннисных матчах.

Проект показывает две реализации одной задачи. `baseline.py` — исходная версия, `optimized.py` — оптимизированная. Каждая запись матча имеет формат `(игрок 1, игрок 2, победитель)`. Функции возвращают словарь с количеством побед каждого игрока.

## Узкое место и оптимизация

Исходная версия для каждого игрока повторно просматривает весь список матчей. При M матчах и P игроках это примерно O(P × M) проверок.

Оптимизированная версия проходит по матчам один раз и использует `collections.Counter`: сложность примерно O(M + P). Результат обеих функций одинаковый.

## Структура

- `src/tennis_stats/baseline.py` — исходный код
- `src/tennis_stats/optimized.py` — оптимизированный код
- `src/tennis_stats/sample_data.py` — генерация одинаковых тестовых данных
- `tests/` — автоматические тесты
- `tools/profile_before_after.py` — cProfile
- `tools/benchmark.py` — измерение времени через timeit
- `tools/memory_check.py` — измерение памяти через tracemalloc
- `reports/` — результаты запусков

## Установка (PowerShell)

Из папки `lab_7`:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[dev]"
```

## Запуск тестов

```powershell
python -m pytest -v
```

## Профилирование

```powershell
python tools/profile_before_after.py
```

Будут сохранены `reports/baseline.prof`, `reports/optimized.prof` и `reports/profile_report.txt`.

## Сравнение времени

```powershell
python tools/benchmark.py
```

Скрипт делает 5 измерений и записывает медиану в `reports/benchmark_results.txt`.

## Сравнение памяти

```powershell
python tools/memory_check.py
```

Результат записывается в `reports/memory_results.txt`.

**Важно:** время и потребление памяти зависят от компьютера. В отчёте используются результаты фактического запуска скриптов, а не заранее придуманные числа.

## Вывод

Узкое место — повторный полный просмотр матчей для каждого игрока. После оптимизации подсчёт выполняется за один проход по матчам. Это уменьшает количество операций, особенно на больших наборах данных.

## Отдельные коммиты по условию лабораторной

Чтобы оптимизация была отдельным коммитом, сначала добавьте только исходную версию:

```powershell
git add lab_7/pyproject.toml lab_7/README.md lab_7/src/tennis_stats/__init__.py lab_7/src/tennis_stats/baseline.py lab_7/src/tennis_stats/sample_data.py
git commit -m "Add baseline tennis statistics project"
```

Затем добавьте оптимизацию, тесты и профилирование:

```powershell
git add lab_7
git commit -m "Optimize tennis statistics and add profiling"
git push
```

Если папка называется иначе, замените `lab_7` на её имя. После этого откройте Pull Request и добавьте в описание сравнение «до / после» из `reports/benchmark_results.txt`.

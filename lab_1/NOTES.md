# Лабораторная работа №1: Инструменты контроля качества и CI

## Исходный проект

- **Название:** FantasyBattle-Refactoring-Kata (Python)
- **Ссылка:** https://github.com/emilybache/FantasyBattle-Refactoring-Kata/tree/main/python
- **Лицензия / источник:** репозиторий Emily Bache для практики рефакторинга и тестирования.

## Что настроено

| Инструмент | Файл | Назначение |
|---|---|---|
| Ruff (lint + format) | `pyproject.toml` | Статический анализ (17 групп правил) и автоформатирование |
| Pyright | `pyproject.toml` | Статическая проверка типов в режиме `strict` |
| pytest | `pyproject.toml`, `tests/test_fantasy_battle.py` | Модульные тесты (включая параметризацию и фикстуры) |
| Makefile | `Makefile` | Команды `install`, `run`, `lint`, `format`, `format-check`, `typecheck`, `test`, `check`, `fix`, `precommit`, `precommit-run`, `clean` |
| pre-commit | `.pre-commit-config.yaml` | Автопроверки перед коммитом (`ruff`, `pyright`, базовые хуки) и перед `git push` (`pytest`) |
| GitHub Actions | `.github/workflows/lab_1_quality.yml` | CI-проверка PR и push для `lab_1/**` |

## Что исправлено в исходном коде

1. Устранён **циклический импорт** между `enemy.py` и `player.py` (`Target` перенесён в `gear.py`).
2. Исправлена ошибка **`NameError: name 'SimpleEnemy' is not defined`** в `player.py` (добавлен явный импорт `SimpleEnemy`).
3. Убраны звёздочные импорты `from gear import *` и неиспользуемый `from typing import List`.
4. Добавлены полные аннотации типов Python 3.12+ (`Sequence[Buff]` вместо инвариантного `list[Buff]`, типы возврата у всех методов и конструкторов) — 0 ошибок в `pyright --strict`.
5. Исправлена опечатка в имени переменной (`feat` → `feet`), магический коэффициент вынесен в константу `STRENGTH_MODIFIER_STEP`.
6. Устранено дублирование обхода слотов экипировки через `Equipment.all_items()`.
7. Добавлен CLI-пример запуска (`python -m fantasy_battle` / `make run`).
8. Заменён пропущенный незавершённый тест `test_player.py` на полноценный набор проходящих pytest-тестов.

## Локальный запуск

```bash
cd lab_1
make install
make precommit
make check
```

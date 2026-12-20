# Лабораторная работа №5: Логирование (Tennis Kata)

## Исходный проект

- **Название:** Tennis-Refactoring-Kata (Python)
- **Ссылка:** https://github.com/marcoemrich/Refactoring-Katas/tree/master/Tennis/python/tennis.py
- **Исходный размер:** 178 строк (≥ 100 строк по условию), логирование полностью отсутствовало.
- **История коммитов:** исходный код вынесен отдельным первым коммитом (`feat(lab_5): add original Tennis kata source code`).

## Архитектура логирования

Настроена стандартная библиотека Python `logging` в модуле [logging_config.py](logging_config.py):

- **Именованный логгер:** иерархия `tennis` → `tennis.game`, `tennis.demo`.
- **Обработчик консоли (`StreamHandler`):** уровень `INFO`, лаконичный формат `время | уровень | логгер | сообщение`.
- **Файловый обработчик с ротацией (`RotatingFileHandler`):** файл `logs/tennis.log`, `maxBytes=512_000`, `backupCount=3`, уровень `DEBUG`, расширенный формат с модулем, функцией и номером строки.

## Точки логирования (9 точек)

| № | Уровень | Модуль | Событие |
|---|---|---|---|
| 1 | `INFO` | `tennis.py` | Инициализация матча (класс реализации, имена игроков) |
| 2 | `DEBUG` | `tennis.py` | Начисление очка игроку и текущий сырой счёт |
| 3 | `WARNING` | `tennis.py` | Передача неизвестного имени игрока в `won_point()` (особенность legacy-логики) |
| 4 | `DEBUG` | `tennis.py` | Расчёт счёта в `score()` |
| 5 | `INFO` | `tennis.py` | Достижение состояния `Deuce` |
| 6 | `INFO` | `tennis.py` | Получение преимущества (`Advantage <player>`) |
| 7 | `INFO` | `tennis.py` | Завершение матча (`Win for <player>`) |
| 8 | `DEBUG` | `tennis.py` | Массовое начисление очков `SetP1Score` / `SetP2Score` |
| 9 | `ERROR` | `demo.py` | Исключение с трассировкой (`logger.exception`) при пустом имени игрока |

## Запуск и тесты

```bash
cd lab_5
python demo.py
pytest test_tennis.py
```

## Пример вывода в консоль

```text
2026-12-20 19:20:00 | INFO     | tennis.game | Match initialized [TennisGameDefactored1]: Alice vs Bob
2026-12-20 19:20:00 | INFO     | tennis.demo | Starting match simulation with 14 rallies
2026-12-20 19:20:00 | INFO     | tennis.game | Match reached Deuce (4-4)
2026-12-20 19:20:00 | ERROR    | tennis.demo | Invalid rally event at step #9
2026-12-20 19:20:00 | WARNING  | tennis.game | Unknown player 'GhostPlayer' in match Alice vs Bob; attributing point to Bob (legacy behavior)
2026-12-20 19:20:00 | INFO     | tennis.game | Match finished: Win for Alice (8-5)
```

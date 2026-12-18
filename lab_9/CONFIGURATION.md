# ЛР9. Послойная конфигурация Expense Tracker

Использован Expense Tracker после рефакторинга из ЛР4. Формат CSV и команды
`add`, `list` и `summary` сохранены.

## Слои

1. `configs/base.yaml` задаёт общие значения.
2. `configs/dev.yaml` или `configs/prod.yaml` переопределяет только нужные
   параметры. OmegaConf объединяет файлы в этом порядке: общий, затем профиль.

Профиль `prod` используется по умолчанию. Он хранит расходы в `expenses.csv`
и наследует из общего слоя группировку по категориям. Профиль `dev` хранит
пробные расходы отдельно, в `expenses.dev.csv`, и по умолчанию строит сводку
по месяцам. Пути считаются относительно каталога приложения, а не текущей папки
терминала. Явный аргумент `summary --by` имеет приоритет над YAML.

## Запуск

Выполнить из каталога `lab_9`:

```bash
python3 -m pip install -r requirements.txt
python3 expense_tracker.py --profile dev add --amount 12.5 --category Food --date 2026-01-15
python3 expense_tracker.py --profile dev summary
python3 expense_tracker.py --profile dev summary --by category
python3 expense_tracker.py --profile prod list
```

Локальные CSV не добавляются в Git.

## Проверка

```bash
python3 -m unittest -v
```

Тесты запускают команды в изолированной временной копии приложения. Они
проверяют наследование настроек, раздельные CSV и приоритет аргумента `--by`.

# Планировщик подготовки к экзаменам

Сначала распределяет ближайшие дедлайны. Дни считаются от единицы, бюджет составляет 120 минут в день.

Из каталога проекта в Python 3.12 выполните

```sh
python study.py
python study.py --sample -o input.json
python study.py input.json --describe
python study.py input.json --json
python study.py input.json -o report.csv
```

Без аргументов используется встроенный пример. На вход принимаются массив JSON или CSV с заголовками в UTF-8. Флаг `--find` ищет подстроку в отчёте, `--limit` ограничивает число строк. Выходной файл должен быть новым.

## Проверки и установка Git-хуков

В каталоге `lab_1/study` с активным виртуальным окружением и GNU Make выполните

```sh
python -m pip install -r requirements.txt
make precommit
```

Команда устанавливает оба хука для текущего клона. Перед коммитом `make fullcheck` запускает Ruff, Pyright и проверку форматирования. Перед отправкой `make fulltest` повторяет эти проверки и запускает pytest. При ошибке Git останавливает операцию.

Хуки проверяют изменения в `lab_1/study/`. В ветках других лабораторных без этого конфига они пропускают проверку. Для ручной проверки этапа отправки из корня репозитория выполните

```sh
pre-commit run --config lab_1/study/.pre-commit-config.yaml --hook-stage pre-push --all-files
```

[Успешная проверка Study в GitHub Actions для коммита ee19832](https://github.com/SemyonSuper777/prog-instruments-labs/actions/runs/51379626566)

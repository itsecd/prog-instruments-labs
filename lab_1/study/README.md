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

Установите зависимости командой `python -m pip install -r requirements.txt`. При наличии GNU Make выполните `make fulltest` и `make precommit`.

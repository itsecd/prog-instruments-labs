# Журнал складских операций

Принимает поступления и списания по порядку. Повторные операции и списания сверх остатка пропускает. Журнал идёт в stderr.

Из каталога проекта в Python 3.12 выполните

```sh
python stock.py
python stock.py --sample -o input.json
python stock.py input.json --describe
python stock.py input.json --json
python stock.py input.json -o report.csv
```

Без аргументов используется встроенный пример. На вход принимаются массив JSON или CSV с заголовками в UTF-8. Флаг `--find` ищет подстроку в отчёте, `--limit` ограничивает число строк. Выходной файл должен быть новым.

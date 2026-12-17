# Разделение расходов поездки

Суммы указаны в копейках. Участники с нулевым вкладом тоже включаются. Лишние копейки распределяются по алфавиту.

Из каталога проекта в Python 3.12 выполните

```sh
python split.py
python split.py --sample -o input.json
python split.py input.json --describe
python split.py input.json --json
python split.py input.json -o report.csv
```

Без аргументов используется встроенный пример. На вход принимаются массив JSON или CSV с заголовками в UTF-8. Флаг `--find` ищет подстроку в отчёте, `--limit` ограничивает число строк. Выходной файл должен быть новым.

Установите pytest и выполните `python -m pytest` из корня репозитория.

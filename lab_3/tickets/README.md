# Валидатор заявок техподдержки

Собственный вариант. Проверяет формат полей заявки, календарную дату и повторы идентификаторов. Возвращает номера записей и ошибочные поля.

Из каталога проекта в Python 3.12 выполните

```sh
python tickets.py
python tickets.py --sample -o input.json
python tickets.py input.json --describe
python tickets.py input.json --json
python tickets.py input.json -o report.csv
```

Без аргументов используется встроенный пример. На вход принимаются массив JSON или CSV с заголовками в UTF-8. Флаг `--find` ищет подстроку в отчёте, `--limit` ограничивает число строк. Выходной файл должен быть новым.

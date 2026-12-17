# Расчёт доставки посылок

Вынесены тарифы из ветвлений, устранено дублирование округления массы и расчёта доплаты. Проверка входа отделена от расчёта стоимости в рублях.

Из каталога проекта в Python 3.12 выполните

```sh
python delivery.py
python delivery.py --sample -o input.json
python delivery.py input.json --describe
python delivery.py input.json --json
python delivery.py input.json -o report.csv
```

Без аргументов используется встроенный пример. На вход принимаются массив JSON или CSV с заголовками в UTF-8. Флаг `--find` ищет подстроку в отчёте, `--limit` ограничивает число строк. Выходной файл должен быть новым.

Проверка границ тарифа — `python -m pytest` с установленным pytest.

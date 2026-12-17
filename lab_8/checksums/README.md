# Асинхронная сверка файлов

Читает локальные файлы блоками в рабочих потоках, одновременно до четырёх файлов. Сравнивает SHA-256 с эталоном при наличии поля expected. Пути считаются от текущей папки.

Из каталога проекта в Python 3.12 выполните

```sh
python checksums.py
python checksums.py --sample -o input.json
python checksums.py input.json --describe
python checksums.py input.json --json
python checksums.py input.json -o report.csv
```

Без аргументов используется встроенный пример. На вход принимаются массив JSON или CSV с заголовками в UTF-8. Флаг `--find` ищет подстроку в отчёте, `--limit` ограничивает число строк. Выходной файл должен быть новым.

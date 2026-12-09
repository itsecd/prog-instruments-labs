# Технологии и методы программирования

## Лабораторная работа №7: «Профайлинг и оптимизация производительности» (Отчёт)
**Автор: Горнов П. Д.**

## Замеры оригинальной программы
На всякий случай продублирую код сюда
```py
import csv
import re
from typing import Dict
from checksum import serialize_result, calculate_checksum

PATTERNS = {
    "telephone": re.compile(r"^[+]7?-[(][0-9]{3}[)]-[0-9]{3}-[0-9]{2}-[0-9]{2}$"),
    "height": re.compile(r"^[0-9][.][0-9]{2}$"),
    "snils": re.compile(r"^[0-9]{11}$"),
    "identifier": re.compile(r"^[0-9]{2}-[0-9]{2}/[0-9]{2}$"),
    "occupation": re.compile(r"^[a-zA-Zа-яА-Я- ]+$"),
    "longitude": re.compile(r"^-?([0-9]|[1-9][0-9]|1[0-8][0-9])[.][0-9]{1,6}$"),
    "blood_type": re.compile(r"^(O|A|B|AB)[+\u2212]$"),
    "issn": re.compile(r"^[0-9]{4}-[0-9]{4}$"),
    "locale_code": re.compile(r"^[a-z]{2,3}(-[a-zA-Z]+){0,2}$"),
    "date": re.compile(r"^[0-9]{4}-(0[1-9]|1[0-2])-([0-2][0-9]|3[0-1])$"),
}


def is_valid_row(row: Dict[str, str]) -> bool:
    for k in row.keys():
        if not PATTERNS[k].match(row[k]):
            return False
    return True


def main(filename: str) -> None:
    invalid_rows = []
    with open(filename, encoding="utf-16") as f:
        reader = csv.DictReader(f, delimiter=";", quotechar='"')
        for i, row in enumerate(reader):
            if not is_valid_row(row):
                invalid_rows.append(i)
    print("Найдено неверных записей:", len(invalid_rows))
    print("Контрольная сумма:", checksum := calculate_checksum(invalid_rows))
    serialize_result(4, checksum)


if __name__ == "__main__":
    main("./4.csv")
```

Основные моменты:

- Программа почти не использует оперативную память, поэтому оптимизация будет проходить по скорости исполнения. (`23.4 MiB`; мкс. `23.5 MiB`)

- `186782 function calls (186501 primitive calls) in 0.100 seconds` Большая часть из вызовов функций - проверки регулярных выражений `re.match` - 95500; Также немало занимают встроенные методы для создания и работы со словарями `dict`

Полный вывод `cProfile` [здесь](./profiling/before_time_profile.txt)
Полный вывод `memory_profiler` [здесь](./profiling/before_mem_profile.txt)

## Первая оптимизация

Идея заключается в том, чтобы избавиться от создания и работы со словарями, для этого `csv.DictReader` заменяется на `csv.reader` ещё дополнительно обращения к регулярным выражениям происходят по индексам

```py
with open(filename, encoding="utf-16") as f:
        reader = csv.reader(f, delimiter=";", quotechar='"')
        header = next(reader)
        validators = [PATTERNS[name].match for name in header]
        # Обращение к функциям выражений напрямую по индексам

        for i, row in enumerate(reader):
            for value, match in zip(row, validators):
                if not match(value):
                    invalid_rows.append(i)
                    break
```

Что это даёт?

`106683 function calls (106402 primitive calls) in 0.067 seconds`
Количество вызовов функций снизилось на 42% и время на треть.

Полный вывод `cProfile` [здесь](./profiling/medium_time_profile.txt)

## Более агрессивная оптимизация

Можно заметить, что всё ещё есть 95500 вызовов `re.match`. По условию задачи нужно валидировать именно строки, а не отдельные колонки, так что почему бы не работать сразу со всей строкой? Это менее гибкий вариант, так как он зависит от точного порядка столбцов в таблице.

```py
MEGA_REGEX = re.compile(
        r"^\"[+]7?-[(][0-9]{3}[)]-[0-9]{3}-[0-9]{2}-[0-9]{2}\";" \
        r"\"[0-9][.][0-9]{2}\";" \
        r"\"[0-9]{11}\";" \
        r"\"[0-9]{2}-[0-9]{2}/[0-9]{2}\";" \
        r"\"[a-zA-Zа-яА-Я- ]+\";" \
        r"\"-?([0-9]|[1-9][0-9]|1[0-8][0-9])[.][0-9]{1,6}\";" \
        r"\"(O|A|B|AB)[+\u2212]\";" \
        r"\"[0-9]{4}-[0-9]{4}\";" \
        r"\"[a-z]{2,3}(-[a-zA-Z]+){0,2}\";" \
        r"\"[0-9]{4}-(0[1-9]|1[0-2])-([0-2][0-9]|3[0-1])\"\n$"
    )

with open(filename, encoding="utf-16") as f:
    f.readline()

    for i, row in enumerate(f.readlines()):
        if not MEGA_REGEX.match(row):
            invalid_rows.append(i)
```

Заодно можно избавиться от библиотеки для чтения `csv` и напрямую читать строки.

Результаты:

`20236 function calls (19970 primitive calls) in 0.027 seconds`

Полный вывод `cProfile` [здесь](./profiling/after_time_profile.txt)

Небольшая таблица с результатами:

| Показатель | До | Оптимизация №1 | Оптимизация №2 |
| -- | :--: | :--: | :--: |
| Время исполнения (сек.) | 0.1 | 0.067 | 0.027 |
| Вызовы функций | 186782 | 106683 | 20236 |

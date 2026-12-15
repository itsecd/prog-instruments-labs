# Как настроить расчёт оценок

За основу взял [программу из четвёртой работы](https://github.com/vladnyry/prog-instruments-labs/blob/lab4/lab_4/grade_statistics/grades.py). Раньше шкала и проходной балл были константами в коде.

Запуск из корня репозитория на Python 3.11 или новее:

```shell
python -m pip install -r lab_9/requirements.txt
python lab_9/grades.py --env dev 59 60 90
python lab_9/grades.py --env prod 59 60 90
python -m unittest discover -s lab_9 -v
```

Сначала программа читает `config/base.yaml`, затем обновляет поля каждого раздела из файла выбранного окружения. Без параметра используется prod.

В обоих примерах сдали двое из трёх. В dev видны исходные оценки и среднее 69.67. В prod исходные оценки скрыты, среднее округляется до 69.7.

Для изменения проходного балла только в dev добавьте в `config/dev.yaml` раздел:

```yaml
grades:
  passing: 75
```

Границы шкалы 0 и 100 сохранятся из основного файла. Теперь в dev сдаст только тот, кто получил 90. В prod результат останется прежним.

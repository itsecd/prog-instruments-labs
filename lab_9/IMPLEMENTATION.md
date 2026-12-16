# Настройки генератора матриц

За основу взят [генератор из ЛР №4](https://github.com/Danilaooyey/prog-instruments-labs/tree/f0ac2d8e96ba4761714489e1dfb03874afb37851/lab_4).
Формат файлов прежний: размер в первой строке, затем строки целых чисел.

```shell
python -m pip install -r lab_9/requirements.txt
python lab_9/matrixGenerate.py --profile dev
python lab_9/matrixGenerate.py --profile prod -s 8 -m1 first.txt -m2 second.txt
```

OmegaConf загружает `configs/base.yaml`, поверх него — выбранный профиль.
Явные параметры CLI имеют приоритет над обоими файлами. `dev` генерирует
две матрицы `4 × 4` с суффиксом `-dev`, `prod` наследует стандартные имена и
использует размер `2000 × 2000`. Без `--profile` включается `prod`.

Конфиги ищутся рядом со скриптом. Относительные пути выходных файлов считаются
от текущего рабочего каталога. Неположительный размер и совпадающие пути
отклоняются до начала генерации.

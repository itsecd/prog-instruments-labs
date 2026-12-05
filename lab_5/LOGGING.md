# Лабораторная работа №5. Логирование

## Исходный код

Мои скрипты для серии экспериментов по умножению матриц на CUDA (результат рефакторинга из лабораторной №4): запуск программы и сбор времени (`run_experiments.py`), генерация входных матриц (`generate_matrix.py`), проверка результата (`verify.py`), усреднение и графики (`analyze_results.py`), общий ввод-вывод матриц (`matrix_io.py`) и константы (`config.py`). Всего около 410 строк кода без тестов. Логирования не было, только `print` с прогрессом. Исходная версия добавлена первыми коммитами ветки без изменений.

## Что сделано

Логирование настроено стандартной библиотекой `logging`, вся настройка в `logging_config.py`.

**Формат записи.** Одна запись — одна строка, поля разделены табуляцией:

```
время UTC	уровень	приложение	хост	логгер	КОД_СОБЫТИЯ	{данные в JSON}
2026-12-05T11:26:29.121Z	ERROR	experiments	vm	experiments.run_experiments	EXECUTION_TIME_MISSING	{"block_size": 32, "kernel": "shared", "size": 400}
```

- время в UTC с миллисекундами (`UtcFormatter`), формат ISO 8601;
- у каждого события есть неизменяемый код (`EXPERIMENT_FINISHED`, `VERIFY_FAILED`, ...), по нему удобно искать и считать события;
- контекст (размер матрицы, размер блока, тип ядра, пути к файлам, время) передаётся отдельными полями JSON, а не склеивается в текст;
- имя приложения и хоста добавляет `ContextFilter`.

**Куда пишется.**
- в файл `logs/experiments.log` со всеми записями от уровня `DEBUG`; файл ротируется (`RotatingFileHandler`, 1 МБ, 3 архива);
- в консоль (stderr) записи от уровня `INFO`;
- если файл недоступен, скрипт не падает: работает только консоль, а в неё пишется предупреждение `LOG_FILE_UNAVAILABLE`.

**Настройка выполняется один раз** в блоке `if __name__ == "__main__"`, а модули только получают логгер через `get_logger`. Поэтому импорт модулей и тесты не создают файлов и не меняют настройки. Повторный вызов `setup_logging` заменяет обработчики и не дублирует записи.

**Безопасность.** В логи попадают только размеры, пути к файлам, коды возврата и первые 200 символов вывода внешней программы. Содержимое матриц и другие данные не пишутся.

**Результат работы по-прежнему выводится через `print`**: итоговая таблица в `analyze_results.py` и сообщения `verify.py` (это результат программы, а не журнал).

## Точки логирования (27 кодов событий)

| Событие | Уровень | Где | Когда |
|---------|---------|-----|-------|
| `APP_STARTED` | INFO / DEBUG | все скрипты | запуск скрипта с аргументами |
| `EXPERIMENTS_PLANNED` | INFO | run_experiments | план серии: число запусков, размеры, блоки |
| `RUN_STARTED` | DEBUG | run_experiments | начало очередного запуска, прогресс `3/72` |
| `EXPERIMENT_STARTED` | DEBUG | run_experiments | параметры одного эксперимента |
| `EXPERIMENT_FINISHED` | INFO | run_experiments | эксперимент завершён, время в секундах |
| `EXECUTION_TIME_MISSING` | ERROR | run_experiments | в выводе программы нет времени |
| `TIME_PARSE_FAILED` | WARNING | run_experiments | строка со временем не разобралась |
| `GENERATOR_FAILED` | WARNING | run_experiments | генератор матриц завершился с ошибкой |
| `PROGRAM_FAILED` | WARNING | run_experiments | CUDA-программа вернула ненулевой код |
| `PROGRAM_NOT_FOUND` | ERROR | run_experiments | исполняемый файл не найден (затем исключение) |
| `RESULTS_SAVED` | INFO / WARNING | run_experiments | CSV записан, сколько успешных и неудачных запусков |
| `MATRICES_GENERATED` | INFO | generate_matrix | матрицы созданы |
| `MATRIX_WRITTEN` / `MATRIX_READ` | DEBUG | matrix_io | запись и чтение файла матрицы |
| `MATRIX_READ_FAILED` | ERROR | matrix_io | файл не прочитан (затем исключение) |
| `VERIFY_PASSED` / `VERIFY_FAILED` | INFO / ERROR | verify | результат совпал или нет, максимальное отклонение |
| `VERIFY_SHAPE_MISMATCH` | ERROR | verify | размеры результата и A·B не совпадают |
| `INVALID_ARGUMENTS` | WARNING | generate_matrix, verify | неверное число аргументов |
| `RESULTS_LOADED` / `RESULTS_READ_FAILED` | INFO / ERROR | analyze_results | CSV прочитан (число строк) или не прочитан |
| `SPEEDUP_SIZES_MISSING` | WARNING | analyze_results | для блока нет данных по некоторым размерам |
| `PLOT_STARTED` / `PLOT_SAVED` | DEBUG / INFO | analyze_results | построение и сохранение графика |
| `PLOTS_DIR_CREATED`, `ANALYSIS_FINISHED` | DEBUG / INFO | analyze_results | служебные события |
| `LOG_FILE_UNAVAILABLE` | WARNING | logging_config | не удалось открыть файл журнала |

Уровни выбраны так: `DEBUG` для подробностей, нужных при отладке (каждая запись матрицы, начало запуска), `INFO` для нормального хода работы, `WARNING` для проблем, после которых работа продолжается, `ERROR` для сбоев, из-за которых результат потерян или скрипт остановится.

## Проверка

Для проверки написаны тесты `test_logging.py` (формат записи, запись в файл, отсутствие дублей, недоступный файл, события в каждом модуле, ошибочные ветки). Прежние 12 тестов проходят без изменений. Запуск:

```
pip install pytest numpy pandas matplotlib
cd lab_5
python -m pytest
```

Результат: 30 passed. Дополнительно я прогнал серию экспериментов с имитацией CUDA-программы, один из запусков которой возвращал ошибку: в журнале появились `PROGRAM_FAILED`, `EXECUTION_TIME_MISSING`, `RESULTS_SAVED` (с `failed: 1`), а `analyze_results.py` записал `SPEEDUP_SIZES_MISSING`. Стиль проверен Ruff (E, W, F, I, N, UP, B, SIM) без замечаний.

# Лабораторная 9: послойные конфиги

Настройки подключены к музыкальному загрузчику из [application-programming-labs-2025, ветка lab2](https://github.com/shplvomg/application-programming-labs-2025/tree/lab2). `configs/base.yaml` задаёт общие значения, `dev.yaml` и `prod.yaml` переопределяют только нужные параметры. Слои объединяются через OmegaConf.

Профили задают каталог, папку вывода, число одновременных загрузок, повторы, таймаут и уровень логирования. Значения можно переопределить переменными `MUSIC_*`, а параметры `--catalog` и `--output-dir` имеют приоритет выше окружения. После объединения конфиг проверяется до запуска загрузок.

Запуск: `python downloader.py --profile dev` или `python downloader.py --profile prod`. Проверки конфигурации: `python -m pytest -q`.

# Лабораторная 1: инструменты качества

В качестве основы взят мой проект музыкального загрузчика из [application-programming-labs-2025, ветка lab2](https://github.com/shplvomg/application-programming-labs-2025/tree/lab2/lab2). В эту папку перенесена его часть, которая читает и записывает CSV-аннотации.

Добавлены Ruff lint/format, строгий Pyright, Makefile, локальные pre-commit и pre-push hooks и GitHub Actions для pull request. CI запускает полный набор проверок из папки `lab_1`.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
make fulltest
```

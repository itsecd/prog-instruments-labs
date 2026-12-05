.PHONY: help install run-task1 run-task2 lint format format-check typecheck fullcheck test fulltest precommit clean

PYTHON ?= python

help:  ## Показать список команд
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

install:  ## Установить инструменты разработки
	$(PYTHON) -m pip install -r requirements-dev.txt

run-task1:  ## Запустить шифрование (задание 1)
	cd task1 && $(PYTHON) encrypt_task1.py

run-task2:  ## Запустить интерактивное расшифрование (задание 2)
	cd task2 && $(PYTHON) decrypt_task2.py

lint:  ## Статический анализ (ruff check)
	ruff check .

format:  ## Автоформатирование (ruff format) и автоисправление замечаний
	ruff format .
	ruff check --fix .

format-check:  ## Проверить форматирование без изменений файлов
	ruff format --check .

typecheck:  ## Проверка типов (pyright)
	pyright

fullcheck: lint format-check typecheck  ## Все статические проверки

test:  ## Запустить тесты, если они есть в проекте
	@if find . -name 'test_*.py' -not -path './.venv/*' | grep -q .; then \
		$(PYTHON) -m pytest; \
	else \
		echo "Тесты в проекте пока отсутствуют"; \
	fi

fulltest: fullcheck test  ## Статические проверки и все тесты

precommit:  ## Установить pre-commit и pre-push хуки
	cd "$$(git rev-parse --show-toplevel)" && pre-commit install -c lab_1/.pre-commit-config.yaml --hook-type pre-commit --hook-type pre-push

clean:  ## Удалить кэши
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .ruff_cache .pytest_cache

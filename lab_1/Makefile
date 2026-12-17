PYTHON ?= python
ARGS   ?=

.PHONY: help install run lint lint-fix format format-check typecheck \
        fullcheck test fulltest precommit clean

help:  ## Показать список команд
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-13s %s\n", $$1, $$2}'

install:  ## Установить dev-зависимости
	$(PYTHON) -m pip install -r requirements-dev.txt

run:  ## Запустить приложение: make run ARGS="total"
	$(PYTHON) -m inventory $(ARGS)

lint:  ## Статический анализ (ruff check)
	$(PYTHON) -m ruff check .

lint-fix:  ## Статический анализ с автоисправлением
	$(PYTHON) -m ruff check --fix .

format:  ## Автоформатирование (ruff format)
	$(PYTHON) -m ruff format .

format-check:  ## Проверка форматирования без изменений
	$(PYTHON) -m ruff format --check .

typecheck:  ## Проверка типов (pyright)
	$(PYTHON) -m pyright

fullcheck: lint format-check typecheck  ## Все статические проверки

test:  ## Запуск тестов
	$(PYTHON) -m pytest

fulltest: fullcheck test  ## Статические проверки + тесты

precommit:  ## Установить git-хуки pre-commit и pre-push
	cd .. && $(PYTHON) -m pre_commit install \
		-c lab_1/.pre-commit-config.yaml --install-hooks \
		--hook-type pre-commit --hook-type pre-push

clean:  ## Удалить кэши
	rm -rf .ruff_cache .pytest_cache .pyright_cache __pycache__ */__pycache__

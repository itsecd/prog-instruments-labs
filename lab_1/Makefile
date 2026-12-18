PYTHON ?= python
LIMIT ?= 5
DATASET_DIR ?= dataset
ANNOTATION_FILE ?= annotation.csv

.PHONY: help install run lint format format-check typecheck fullcheck precommit precommit-run clean

help:
	@echo "Доступные команды (запускать из папки lab_1/):"
	@echo "  make install       - установить зависимости проекта и dev-инструменты"
	@echo "  make run           - запустить скачивание (LIMIT, DATASET_DIR, ANNOTATION_FILE)"
	@echo "  make lint          - запустить линтер (ruff check)"
	@echo "  make format        - отформатировать код (ruff format)"
	@echo "  make format-check  - проверить форматирование без изменений"
	@echo "  make typecheck     - запустить проверку типов (pyright)"
	@echo "  make fullcheck     - запустить все статические проверки"
	@echo "  make precommit     - установить pre-commit и pre-push хуки"
	@echo "  make precommit-run - вручную прогнать все хуки на файлах lab_1/"
	@echo "  make clean         - удалить кэши и скачанные артефакты"

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

run:
	$(PYTHON) main.py --limit $(LIMIT) --dataset_dir $(DATASET_DIR) --annotation_file $(ANNOTATION_FILE)

lint:
	ruff check --config pyproject.toml .

format:
	ruff format --config pyproject.toml .

format-check:
	ruff format --check --config pyproject.toml .

typecheck:
	pyright -p pyproject.toml

fullcheck: lint format-check typecheck

precommit:
	cd .. && pre-commit install --config lab_1/.pre-commit-config.yaml --hook-type pre-commit --hook-type pre-push

precommit-run:
	cd .. && pre-commit run --config lab_1/.pre-commit-config.yaml --all-files
	cd .. && pre-commit run --config lab_1/.pre-commit-config.yaml --hook-stage pre-push --all-files

clean:
	rm -rf __pycache__ .ruff_cache *.egg-info $(DATASET_DIR) $(ANNOTATION_FILE)

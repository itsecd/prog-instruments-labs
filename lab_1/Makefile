.PHONY: help install lint format format-check typecheck test fullcheck fulltest precommit clean

PYTHON ?= python3
RUFF := ruff
PYRIGHT := pyright
PYTEST := pytest

LAB_DIR := lab_1
PRECOMMIT_CONFIG := $(LAB_DIR)/.pre-commit-config.yaml

help:
	@echo "Доступные команды:"
	@echo "  make install       — установить зависимости"
	@echo "  make lint          — ruff check"
	@echo "  make format        — ruff format (автоформат)"
	@echo "  make format-check  — проверить форматирование"
	@echo "  make typecheck     — pyright"
	@echo "  make test          — pytest"
	@echo "  make fullcheck     — lint + format-check + typecheck"
	@echo "  make fulltest      — fullcheck + test"
	@echo "  make precommit     — установить git hooks"
	@echo "  make clean         — удалить кэши"

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r $(LAB_DIR)/requirements.txt
	$(PYTHON) -m pip install ruff pyright pytest pre-commit

lint:
	$(RUFF) check $(LAB_DIR)

format:
	$(RUFF) format $(LAB_DIR)

format-check:
	$(RUFF) format --check $(LAB_DIR)

typecheck:
	$(PYRIGHT) --project $(LAB_DIR)/pyproject.toml

test:
	$(PYTEST) $(LAB_DIR) -q

fullcheck: lint format-check typecheck

fulltest: fullcheck test

precommit:
	pre-commit install --config $(PRECOMMIT_CONFIG) --hook-type pre-commit --hook-type pre-push

clean:
	rm -rf $(LAB_DIR)/.pytest_cache $(LAB_DIR)/.ruff_cache $(LAB_DIR)/.pyright
	find $(LAB_DIR) -type d -name __pycache__ -delete

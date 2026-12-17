.PHONY: help install lint format format-check typecheck test fullcheck fulltest precommit clean

PYTHON ?= python3
RUFF := ruff
PYRIGHT := pyright
PYTEST := pytest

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
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install ruff pyright pytest pre-commit

lint:
	$(RUFF) check .

format:
	$(RUFF) format .

format-check:
	$(RUFF) format --check .

typecheck:
	$(PYRIGHT)

test:
	$(PYTEST) -q

fullcheck: lint format-check typecheck

fulltest: fullcheck test

precommit:
	pre-commit install --hook-type pre-commit --hook-type pre-push

clean:
	rm -rf .pytest_cache .ruff_cache .pyright
	find . -type d -name __pycache__ -delete
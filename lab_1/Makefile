PYTHON ?= python3
RUFF ?= ruff
PYRIGHT ?= pyright

.PHONY: install lint format format-check typecheck fullcheck run precommit test

install:
	$(PYTHON) -m pip install -r requirements.txt

lint:
	$(RUFF) check .

format:
	$(RUFF) format .

format-check:
	$(RUFF) format --check .

typecheck:
	$(PYRIGHT)

fullcheck: lint format-check typecheck

run:
	$(PYTHON) main.py data.txt output.txt

precommit:
	pre-commit install
	pre-commit install --hook-type pre-push

test:
	@echo "Тестов пока нет — пропускаем"
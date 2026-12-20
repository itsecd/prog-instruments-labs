PYTHON ?= python3

.PHONY: install lint format format-check typecheck test check precommit install-hooks run

install:
	$(PYTHON) -m pip install -r requirements-dev.txt

lint:
	$(PYTHON) -m ruff check .

format:
	$(PYTHON) -m ruff format .

format-check:
	$(PYTHON) -m ruff format --check .

typecheck:
	$(PYTHON) -m pyright

test:
	$(PYTHON) -m pytest -q

check: lint format-check typecheck test

precommit:
	$(PYTHON) -m pre_commit install --config .pre-commit-config.yaml

install-hooks: precommit

run:
	$(PYTHON) main.py
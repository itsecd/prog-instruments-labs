PYTHON ?= python

.PHONY: lint format types check precommit
lint:
	$(PYTHON) -m ruff check --config ruff.toml .

format:
	$(PYTHON) -m ruff format --config ruff.toml .

types:
	$(PYTHON) -m pyright --project pyrightconfig.json

check: lint types
	$(PYTHON) -m ruff format --check --config ruff.toml .

precommit:
	cd .. && $(PYTHON) -m pre_commit install --config lab_1/.pre-commit-config.yaml

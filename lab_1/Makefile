PYTHON ?= python

.PHONY: lint format format-check typecheck test fullcheck fulltest precommit prepush

lint:
	$(PYTHON) -m ruff check .

format:
	$(PYTHON) -m ruff format .

format-check:
	$(PYTHON) -m ruff format --check .

typecheck:
	$(PYTHON) -m pyright --pythonpath $(shell command -v $(PYTHON))

test:
	$(PYTHON) -m pytest -q

fullcheck: lint format-check typecheck

fulltest: fullcheck test

precommit:
	$(PYTHON) -m pre_commit install --config .pre-commit-config.yaml
	$(PYTHON) -m pre_commit install --config .pre-commit-config.yaml --hook-type pre-push

prepush:
	$(PYTHON) -m pre_commit run --config .pre-commit-config.yaml --hook-stage pre-push --all-files

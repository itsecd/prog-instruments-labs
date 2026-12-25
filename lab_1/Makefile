APP_DIR := coal_alert
SETTINGS := settings.json

PYTHON ?= python
RUFF ?= ruff
PYRIGHT ?= pyright
PRECOMMIT ?= pre-commit

.DEFAULT_GOAL := help
.PHONY: help install install-dev run run-cli run-gui lint lint-fix format format-check typecheck test fullcheck fulltest precommit

help:
	@echo "Available commands o algo:"
	@echo "  make install         - install runtime dependencies"
	@echo "  make install-dev     - install runtime and dev/CI dependencies"
	@echo "  make run / run-cli   - run collision experiments in CLI mode"
	@echo "  make run-gui         - launch PyQt5 GUI"
	@echo "  make lint            - run ruff linter"
	@echo "  make lint-fix        - run ruff linter with autofix"
	@echo "  make format          - format code with ruff"
	@echo "  make format-check    - check formatting without modifying files"
	@echo "  make typecheck       - run pyright static type checker"
	@echo "  make test            - run unit tests"
	@echo "  make fullcheck       - run lint, format-check and typecheck"
	@echo "  make fulltest        - run all static checks and tests"
	@echo "  make precommit       - install pre-commit and pre-push hooks"

install:
	$(PYTHON) -m pip install -r requirements.txt

install-dev:
	$(PYTHON) -m pip install -r requirements-dev.txt

run: run-cli

run-cli:
	cd $(APP_DIR) && $(PYTHON) main.py --cli --json-path $(SETTINGS)

run-gui:
	cd $(APP_DIR) && $(PYTHON) main.py --gui

lint:
	$(RUFF) check .

lint-fix:
	$(RUFF) check --fix .

format:
	$(RUFF) format .

format-check:
	$(RUFF) format --check .

typecheck:
	$(PYRIGHT) $(if $(wildcard .venv/Scripts/python.exe),--pythonpath .venv/Scripts/python.exe,$(if $(wildcard .venv/bin/python),--pythonpath .venv/bin/python))

test:
	$(PYTHON) -m unittest discover -s $(APP_DIR) -p "*unittests.py" -v

fullcheck: lint format-check typecheck

fulltest: fullcheck test

precommit:
	cd .. && $(PRECOMMIT) install -c lab_1/.pre-commit-config.yaml --hook-type pre-commit --hook-type pre-push

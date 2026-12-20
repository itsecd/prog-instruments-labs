# Makefile for lab_1 (FantasyBattle).
# Run from the lab_1 directory:
#   make install && make check
# Override Python interpreter if needed:  make check PYTHON=python3

PYTHON ?= python
SRC := fantasy_battle tests

.DEFAULT_GOAL := help
.PHONY: help venv install run lint lint-fix format format-check typecheck \
	test check fix precommit precommit-run clean

help: ## Show this help
	@$(PYTHON) -c "import re; [print(f'  make {m[0]:<14} {m[1]}') for m in re.findall(r'^([a-z-]+):.*?## (.*)$$', open('Makefile', encoding='utf-8').read(), re.M)]"

venv: ## Create a virtual environment in .venv
	$(PYTHON) -m venv .venv

install: ## Install dev tools (ruff, pyright, pytest, pre-commit)
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements-dev.txt

run: ## Run the FantasyBattle CLI demo
	$(PYTHON) -m fantasy_battle

lint: ## Static analysis (ruff check)
	$(PYTHON) -m ruff check $(SRC)

lint-fix: ## Static analysis with auto-fix
	$(PYTHON) -m ruff check --fix $(SRC)

format: ## Auto-format the code (ruff format)
	$(PYTHON) -m ruff format $(SRC)

format-check: ## Check formatting without modifying files
	$(PYTHON) -m ruff format --check --diff $(SRC)

typecheck: ## Type checking (pyright, strict mode)
	$(PYTHON) -m pyright

test: ## Run unit tests (pytest)
	$(PYTHON) -m pytest

check: lint format-check typecheck test ## Run ALL checks (same as CI)

fix: lint-fix format ## Auto-fix lint issues and format the code

precommit: ## Install git hooks (pre-commit + pre-push)
	cd .. && $(PYTHON) -m pre_commit install --config lab_1/.pre-commit-config.yaml --hook-type pre-commit --hook-type pre-push

precommit-run: ## Run all pre-commit hooks on all lab_1 files
	cd .. && $(PYTHON) -m pre_commit run --config lab_1/.pre-commit-config.yaml --all-files

clean: ## Remove caches
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for n in ('.ruff_cache', '.pytest_cache', '__pycache__') for p in pathlib.Path('.').rglob(n) if '.venv' not in p.parts]"

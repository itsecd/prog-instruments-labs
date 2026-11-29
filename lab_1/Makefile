RUFF ?= ruff
PYRIGHT ?= pyright
PYTHON ?= python
PRE_COMMIT ?= pre-commit

.PHONY: check lint format format-check typecheck run precommit

check: lint format-check typecheck

lint:
	$(RUFF) check \
		--config ruff.toml \
		expense_tracker.py

format:
	$(RUFF) format \
		--config ruff.toml \
		expense_tracker.py

format-check:
	$(RUFF) format \
		--check \
		--config ruff.toml \
		expense_tracker.py

typecheck:
	$(PYRIGHT) \
		--project pyrightconfig.json

run:
	$(PYTHON) expense_tracker.py --help

precommit:
	$(PRE_COMMIT) install \
		--hook-type pre-commit \
		--hook-type pre-push \
		--config "$(CURDIR)/.pre-commit-config.yaml"

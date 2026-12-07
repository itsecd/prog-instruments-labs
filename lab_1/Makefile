PYTHON := $(shell if [ -x ../.venv/bin/python ]; then echo "$(abspath ../.venv/bin/python)"; elif [ -x .venv/bin/python ]; then echo "$(abspath .venv/bin/python)"; elif [ -n "$$VIRTUAL_ENV" ]; then echo "$$VIRTUAL_ENV/bin/python"; else command -v python3; fi)

.PHONY: lint format format-check typecheck test fullcheck fulltest precommit

lint:
	"$(PYTHON)" -m ruff check .

format:
	"$(PYTHON)" -m ruff format .

format-check:
	"$(PYTHON)" -m ruff format --check .

typecheck:
	"$(PYTHON)" -m pyright --pythonpath "$(PYTHON)"

test:
	"$(PYTHON)" -m pytest -v

fullcheck: lint format-check typecheck

fulltest: fullcheck test

precommit:
	cd .. && "$(PYTHON)" -m pre_commit install --config lab_1/.pre-commit-config.yaml --hook-type pre-commit --hook-type pre-push --allow-missing-config
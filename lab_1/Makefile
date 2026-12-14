
.PHONY: lint format format-check typecheck fix fullcheck precommit

lint:
	ruff check .

format:
	ruff format .

format-check:
	ruff format --check .

typecheck:
	pyright

fix:
	ruff check . --fix
	ruff format .

fullcheck: lint format-check typecheck

precommit:
	cd .. && pre-commit install --config lab_1/.pre-commit-config.yaml --hook-type pre-commit --hook-type pre-push

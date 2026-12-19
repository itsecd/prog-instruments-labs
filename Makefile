.PHONY: lint format format-check typecheck fullcheck precommit

lint:
	ruff check lab_1

format:
	ruff check --fix lab_1
	ruff format lab_1

format-check:
	ruff format --check lab_1

typecheck:
	pyright

fullcheck: lint format-check typecheck

precommit:
	pre-commit install --hook-type pre-commit --hook-type pre-push

.PHONY: setup run decrypt lint format format-check typecheck fullcheck precommit

setup:
	pip install ruff pyright pre-commit

run:
	python src/task_1.py

decrypt:
	python src/task_2.py

lint:
	ruff check src

format:
	ruff format src

format-check:
	ruff format --check src

typecheck:
	pyright

fullcheck: format-check lint typecheck

precommit:
	pre-commit install
	pre-commit install --hook-type pre-push

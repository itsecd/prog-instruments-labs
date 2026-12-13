.PHONY: install lint format typecheck fullcheck test precommit

install:
	pip install -r requirements.txt
	pip install ruff pyright pre-commit pytest

lint:
	ruff check .

format:
	ruff format .

typecheck:
	pyright .

fullcheck: lint typecheck

test:
	pytest .

precommit:
	pre-commit install
	pre-commit install --hook-type pre-push
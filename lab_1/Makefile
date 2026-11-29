.PHONY: install lint format typecheck test fullcheck precommit

install:
	pip install -r requirements.txt

lint:
	ruff check .

format:
	ruff format .

typecheck:
	pyright .

test:
	pytest

fullcheck: lint typecheck test

precommit:
	pre-commit install
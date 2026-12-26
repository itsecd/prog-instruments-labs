.PHONY: lint format typecheck fullcheck test fulltest precommit

lint:
	ruff check .

format:
	ruff format .
	
format-check:
	python -m ruff format --check .

typecheck:
	pyright .
	
fullcheck: lint format-check typecheck	

test:
	pytest -v

fulltest: fullcheck test

precommit:
	python -m pre_commit install --config lab_1/.pre-commit-config.yaml --hook-type pre-commit --hook-type pre-push
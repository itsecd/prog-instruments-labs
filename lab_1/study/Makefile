.PHONY: lint format typecheck fullcheck test fulltest precommit
lint:
	ruff check .
format:
	ruff format .
typecheck:
	pyright
fullcheck: lint typecheck
	ruff format --check .
test:
	python -m pytest -q
fulltest: fullcheck test
precommit:
	cd ../.. && pre-commit install --config lab_1/study/.pre-commit-config.yaml --hook-type pre-commit --hook-type pre-push --allow-missing-config

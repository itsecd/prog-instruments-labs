.PHONY: lint format format-check typecheck test fullcheck fulltest precommit
lint:
	ruff check .
format:
	ruff format .
format-check:
	ruff format --check .
typecheck:
	pyright
test:
	python -m pytest -q
fullcheck: lint format-check typecheck
fulltest: fullcheck test
precommit:
	cd .. && pre-commit install -c lab_1/.pre-commit-config.yaml --hook-type pre-commit --hook-type pre-push


.PHONY: lint format format-check typecheck fix fullcheck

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

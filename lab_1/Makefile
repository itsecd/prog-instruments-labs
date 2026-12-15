.PHONY: lint format format-check typecheck fullcheck precommit

lint:
	../.venv/Scripts/ruff.exe check .

format:
	../.venv/Scripts/ruff.exe format .

format-check:
	../.venv/Scripts/ruff.exe format --check .

typecheck:
	../.venv/Scripts/pyright.exe fixed_snake.py

fullcheck: lint format-check typecheck

precommit:
	../.venv/Scripts/pre-commit.exe install
	../.venv/Scripts/pre-commit.exe install --hook-type pre-push

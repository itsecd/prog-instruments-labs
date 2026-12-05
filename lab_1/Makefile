.PHONY: install lint format format-check typecheck test fulltest precommit

install:
	pip install -r requirements.txt

lint:
	ruff check .

format:
	ruff format .

format-check:
	ruff format --check .

typecheck:
	pyright .

test:
	pytest .

fulltest: lint format-check typecheck test
	@echo "All checks passed!"

precommit:
	pre-commit install
	pre-commit install --hook-type pre-push
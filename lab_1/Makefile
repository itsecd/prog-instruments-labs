.PHONY: help install run lint format format-check typecheck fullcheck test fulltest clean precommit precommit-run

help:
	@echo "Available targets:"
	@echo "  install       Install dependencies"
	@echo "  run           Run the program"
	@echo "  lint          Check code with Ruff"
	@echo "  format        Format code"
	@echo "  format-check  Check formatting"
	@echo "  typecheck     Check types with Pyright"
	@echo "  fullcheck     Run all static checks"
	@echo "  test          Run tests"
	@echo "  fulltest      Run checks and tests"
	@echo "  clean         Remove generated files"
	@echo "  precommit     Install Git hooks"
	@echo "  precommit-run Run Git hooks manually"

install:
	python3 -m pip install -r requirements.txt

run:
	python3 lab1.py data.txt result.txt

lint:
	ruff check .

format:
	ruff format .

format-check:
	ruff format --check .

typecheck:
	pyright

fullcheck: lint format-check typecheck

test:
	python3 -m pytest -v

fulltest: fullcheck test

clean:
	rm -rf __pycache__ .pytest_cache .ruff_cache result.txt

precommit:
	cd .. && pre-commit install --config lab_1/.pre-commit-config.yaml --hook-type pre-commit --hook-type pre-push

precommit-run:
	cd .. && pre-commit run --config lab_1/.pre-commit-config.yaml --all-files
	cd .. && pre-commit run --config lab_1/.pre-commit-config.yaml --all-files --hook-stage pre-push

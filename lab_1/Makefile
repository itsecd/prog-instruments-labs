FP ?= sequences
TR ?= results.txt

.PHONY: lint format format-check typecheck fullcheck run precommit precommit-run clean

run:
	python tests.py -fp $(FP) -tr $(TR)

lint:
	ruff check .

format:
	ruff format .

format-check:
	ruff format --check .

typecheck:
	pyright .

fullcheck: lint format-check typecheck

precommit:
	cd .. && pre-commit install --config lab_1/.pre-commit-config.yaml
	cd .. && pre-commit install --hook-type pre-push --config lab_1/.pre-commit-config.yaml

precommit-run:
	cd .. && pre-commit run --config lab_1/.pre-commit-config.yaml --all-files

clean:
	powershell -Command "Remove-Item -Recurse -Force __pycache__, .ruff_cache -ErrorAction SilentlyContinue"

FP ?= lab_1/sequences
TR ?= lab_1/results.txt

.PHONY: lint format format-check typecheck fullcheck run precommit precommit-run clean

run:
	python lab_1/tests.py -fp $(FP) -tr $(TR)

lint:
	ruff check lab_1/

format:
	ruff format lab_1/

format-check:
	ruff format --check lab_1/

typecheck:
	pyright lab_1/

fullcheck: lint format-check typecheck

precommit:
	pre-commit install
	pre-commit install --hook-type pre-push

precommit-run:
	pre-commit run --all-files

clean:
	powershell -Command "Remove-Item -Recurse -Force __pycache__, .ruff_cache, lab_1/__pycache__, lab_1/.ruff_cache -ErrorAction SilentlyContinue"

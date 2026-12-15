ifeq ($(OS),Windows_NT)
    PYTHON = .venv/Scripts/python.exe
else
    PYTHON = python
endif

.PHONY: install lint format format-check typecheck test fulltest precommit

install:
	$(PYTHON) -m pip install -r requirements.txt

lint:
	$(PYTHON) -m ruff check .

format:
	$(PYTHON) -m ruff format .

format-check:
	$(PYTHON) -m ruff format --check .

typecheck:
	$(PYTHON) -m pyright .

test:
	$(PYTHON) -m pytest .

fulltest: lint format-check typecheck test
	@echo "All checks passed!"

precommit:
	pre-commit install
	pre-commit install --hook-type pre-push
INPUT ?= data.txt
OUTPUT ?= result.txt
LOCAL_VENV := $(firstword $(wildcard .venv ../.venv) .venv)
VENV ?= $(if $(VIRTUAL_ENV),$(VIRTUAL_ENV),$(LOCAL_VENV))

ifeq ($(OS),Windows_NT)
    PYTHON ?= python
    CREATE = if not exist "$(VENV)\pyvenv.cfg" $(PYTHON) -m venv "$(VENV)"
    PY = "$(VENV)\Scripts\python.exe"
else
    PYTHON ?= python3
    CREATE = test -f "$(VENV)/pyvenv.cfg" || $(PYTHON) -m venv "$(VENV)"
    PY = "$(VENV)/bin/python"
endif

.PHONY: install run lint format format-check typecheck test fullcheck fulltest precommit hooks-check

install:
	$(CREATE)
	$(PY) -m pip install -r requirements.txt

run:
	$(PY) main.py "$(INPUT)" "$(OUTPUT)"

lint:
	$(PY) -m ruff check .

format:
	$(PY) -m ruff format .

format-check:
	$(PY) -m ruff format --check .

typecheck:
	$(PY) -m pyright --warnings

test:
	$(PY) -m unittest discover -s tests -v

fullcheck: lint format-check typecheck
fulltest: fullcheck test

precommit:
	$(PY) -m pre_commit install -t pre-commit -t pre-push

hooks-check:
	$(PY) -m pre_commit run --hook-stage pre-commit --files main.py
	$(PY) -m pre_commit run --hook-stage pre-push --files main.py

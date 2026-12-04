.PHONY: install run lint format format-check typecheck fullcheck precommit clean

install:
	pip install -r requirements-dev.txt
	$(MAKE) precommit

run:
	python task1.py

lint:
	ruff check .

format:
	ruff check --fix .
	ruff format .

format-check:
	ruff format --check .

typecheck:
	pyright

fullcheck: lint format-check typecheck

precommit:
	pre-commit install --hook-type pre-commit --hook-type pre-push

clean:
	rm -rf .ruff_cache __pycache__ encrypted.txt decrypted.txt

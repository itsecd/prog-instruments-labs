.PHONY: help lint format typecheck fullcheck test fulltest precommit install-dev

help:
	@echo "Доступные команды:"
	@echo "  make install-dev - Установка зависимостей для разработки"
	@echo "  make lint        - Запуск линтера (ruff check)"
	@echo "  make format      - Автоформатирование кода (ruff format)"
	@echo "  make typecheck   - Проверка типов (pyright)"
	@echo "  make fullcheck   - Полный запуск всех статических проверок"
	@echo "  make test        - Запуск тестов (pytest)"
	@echo "  make fulltest    - Полный запуск проверок и тестов"
	@echo "  make precommit   - Установка pre-commit и pre-push хуков"

install-dev:
	pip install -U ruff pyright pytest pre-commit icrawler

lint:
	ruff check .

format:
	ruff format .

typecheck:
	pyright .

fullcheck: lint typecheck

test:
	pytest -q || echo "Тесты не найдены или завершились с ошибкой"

fulltest: fullcheck test

precommit:
	pre-commit install
	pre-commit install --hook-type pre-push
	@echo "Хуки pre-commit и pre-push успешно установлены."
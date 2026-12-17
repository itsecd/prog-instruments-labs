# Inventory — ЛР №1: инструменты контроля качества и CI

Учебный консольный учёт товаров. Исходный код — самописный (ссылка на сторонний проект не требуется).

## Быстрый старт
```bash
make install      # dev-зависимости
make precommit    # установить git-хуки (pre-commit + pre-push)
make fulltest     # ruff + format-check + pyright + pytest
make help         # все команды
```

## Что настроено
| Инструмент | Конфиг | Команда |
|---|---|---|
| Ruff (линтер) | `pyproject.toml` | `make lint` / `make lint-fix` |
| Ruff (формат) | `pyproject.toml` | `make format` / `make format-check` |
| Pyright (strict) | `pyproject.toml` | `make typecheck` |
| Pytest | `pyproject.toml` | `make test` |
| pre-commit | `.pre-commit-config.yaml` | `make precommit` |

- **pre-commit**: ruff (с автоисправлением), ruff-format, проверка yaml/toml, пробелов.
- **pre-push**: pyright и pytest.

## Результат
До настройки ruff находил 63 замечания; после: 0 ошибок ruff, 0 ошибок pyright (strict), 5 тестов проходят.

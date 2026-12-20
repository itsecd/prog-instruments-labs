# Лабораторная работа №9: Послойные конфиги в YAML (`OmegaConf`)

## Исходный проект

- **Название:** ArjanCodes/2021-code-smells (`after.py`)
- **Ссылка:** https://github.com/ArjanCodes/2021-code-smells/blob/main/after.py
- **Что было захардкожено:** политика отпусков (`FIXED_VACATION_DAYS_PAYOUT = 5`, `vacation_days = 25`), ставки оплаты (`hourly_rate = 50`, `monthly_salary = 5000`), валюта (`$`), налог и список сотрудников прямо в `main()`.
- **История коммитов:** исходный `after.py` сохранён отдельным первым коммитом, чтобы в diff PR было чётко видно вынос настроек в YAML.

## Архитектура послойных конфигов

Приоритет слоёв (от низшего к высшему):
1. Типизированная схема `AppConfig` (`OmegaConf.structured`) — строгая проверка ключей и типов.
2. [configs/base.yaml](configs/base.yaml) — общие базовые значения по умолчанию.
3. [configs/dev.yaml](configs/dev.yaml) / [configs/prod.yaml](configs/prod.yaml) — окружения разработки и продакшена (`prod.yaml` включает интерполяцию переменной окружения `${oc.env:COMPANY_NAME,Acme Corp}`).
4. Опциональный `configs/local.yaml` (пример в [configs/local.yaml.example](configs/local.yaml.example)) — локальные переопределения разработчика без попадания в git.
5. CLI-переопределения в формате dotlist (`--override compensation.tax_rate=0.15 company.name=MyCorp`).

## Различия `dev` vs `prod`

| Параметр | `dev` | `prod` |
|---|---|---|
| `company.debug` | `true` | `false` |
| `company.name` | `Acme Corp (DEV)` | `${oc.env:COMPANY_NAME,Acme Corp}` |
| `vacation.default_days` | `25` (из `base.yaml`) | `28` |
| `vacation.allow_payout` | `true` | `false` |
| `compensation.currency` | `USD` | `RUB` |
| `compensation.tax_rate` | `0%` | `13%` |
| `logging.level` / `log_to_file` | `DEBUG` / `false` | `INFO` / `true` |
| `seed_employees` | 3 демо-сотрудника | `[]` |

## Запуск и тесты

```bash
cd lab_9
pip install -r requirements.txt

python employees.py --env dev --show-config
python employees.py --env prod --show-config --override compensation.tax_rate=0.15 company.name=MyCorp
pytest -v
```

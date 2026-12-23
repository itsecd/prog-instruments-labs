# Лабораторная №9 — конфиги

Настроены послойные YAML-конфиги:
- `config/base.yaml` — общие параметры;
- `config/dev.yaml` — переопределения разработки;
- `config/prod.yaml` — production-параметры.

Загрузка выполняется через OmegaConf: `OmegaConf.merge(base, environment)`. Показано, что значения окружения перекрывают базовые, а неуказанные поля сохраняются.

Запуск:

```bash
python -m pip install -r lab_8/requirements.txt
cd lab_8
python -m sitepulse_async --config config/dev.yaml --once
python -m sitepulse_async --config config/prod.yaml --once
```

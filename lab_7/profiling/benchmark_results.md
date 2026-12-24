# Результаты профилирования

Сценарий: `profile_scenario.py`
- 200 итераций `FileManager.load_json("settings.json")`
- 200 итераций RSA encrypt/decrypt (каждая итерация читает и парсит PEM-ключи)
- 20 итераций SEED encrypt/decrypt на 1 MB данных

## До оптимизации

- `Total time`: <значение из lab_7_before>
- Топ функций по cumulative time: см. `profile_before.txt`
- Количество вызовов `serialization.load_pem_public_key` / `load_pem_private_key`: 200 / 200
- Количество вызовов `FileManager.read` для `settings.json`: 200+

## После оптимизации

- `Total time`: <значение из lab_7>
- `serialization.load_pem_public_key` / `load_pem_private_key`: 1 / 1 (кэш)
- `FileManager.load_json` для `settings.json`: 1 (кэш)
- Улучшение по времени: <процент>

## Вывод

Узкие места — повторное чтение и парсинг PEM-ключей и повторное чтение JSON-настроек.
Кэширование через `functools.lru_cache` устраняет эти повторные дорогие операции.
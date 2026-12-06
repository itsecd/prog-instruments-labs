# Результаты профайлинга (ЛР №7)

Тест: 150 экспериментов поиска коллизий 12-битного SHA-256 (`lab_7/profile_app.py`, `cProfile` + `tracemalloc`).

## Сводка «До / После»

| Метрика | До | После | Изменение |
| --- | :---: | :---: | :---: |
| Время выполнения | 1.863 с | 0.188 с | **9.9× быстрее** |
| Вызовы функций (`ncalls`) | 1 579 419 | 46 319 | **34× меньше** |
| Пиковая RAM (`tracemalloc`) | 34.36 КБ | 29.17 КБ | **-15%** |

## Top-10 функций по `cumtime` — До оптимизации (`1.863 с`, `1 579 419` вызовов)

| № | Функция | `ncalls` | `tottime` (с) | `cumtime` (с) |
| :-: | --- | --: | --: | --: |
| 1 | `profile_app.py:14 (run_benchmark)` | 1 | 0.000 | 1.863 |
| 2 | `collisions.py:27 (run_experiment_series)` | 1 | 0.005 | 1.863 |
| 3 | `collisions.py:8 (find_single_collision)` | 150 | 0.048 | 1.857 |
| 4 | `hash_utils.py:6 (generate_string)` | 13 104 | 0.099 | 1.536 |
| 5 | `{method 'join' of 'str' objects}` | 13 104 | 0.130 | 1.437 |
| 6 | `hash_utils.py:13 (<genexpr>)` | 222 768 | 0.141 | 1.308 |
| 7 | `random.py:341 (choice)` | 209 664 | 0.271 | 1.166 |
| 8 | `random.py:242 (_randbelow_with_getrandbits)` | 209 664 | 0.516 | 0.811 |
| 9 | `hash_utils.py:16 (get_short_hash)` | 13 104 | 0.128 | 0.273 |
| 10 | `{method 'bit_length' of 'int' objects}` | 209 664 | 0.242 | 0.242 |

## Top-10 функций по `cumtime` — После оптимизации (`0.188 с`, `46 319` вызовов)

| № | Функция | `ncalls` | `tottime` (с) | `cumtime` (с) |
| :-: | --- | --: | --: | --: |
| 1 | `profile_app.py:14 (run_benchmark)` | 1 | 0.000 | 0.188 |
| 2 | `collisions.py:39 (run_experiment_series)` | 1 | 0.003 | 0.188 |
| 3 | `collisions.py:8 (find_single_collision)` | 150 | 0.086 | 0.186 |
| 4 | `{method 'digest' of '_hashlib.HASH' objects}` | 11 427 | 0.043 | 0.043 |
| 5 | `{method 'to_bytes' of 'int' objects}` | 11 427 | 0.021 | 0.021 |
| 6 | `{built-in method _hashlib.openssl_sha256}` | 11 427 | 0.019 | 0.019 |
| 7 | `{method 'getrandbits' of '_random.Random' objects}` | 11 427 | 0.017 | 0.017 |
| 8 | `{method 'hex' of 'bytes' objects}` | 300 | 0.001 | 0.001 |
| 9 | `{built-in method builtins.print}` | 1 | 0.000 | 0.000 |
| 10 | `{method 'get' of 'dict' objects}` | 150 | 0.000 | 0.000 |
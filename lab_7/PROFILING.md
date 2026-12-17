# Отчёт о профайлинге и оптимизации производительности

## Инструменты профайлинга
- **`cProfile` + `pstats`** — поиск узких мест по процессору (CPU) и числу вызовов функций (`ncalls`, `tottime`, `cumtime`).
- **`tracemalloc`** — отслеживание пиковых аллокаций оперативной памяти (RAM).
- **`time.perf_counter`** — замер реального времени выполнения без накладных расходов профайлера.

Для воспроизведения замеров запустите скрипт:
```bash
python lab_7/profile_benchmark.py
```

---

## Найденные узкие места (до оптимизации, коммит `c16376e`)

### 1. Принудительная перерисовка `tqdm` на каждой итерации (`collision.py`)
Вызов `pbar.set_postfix(current=candidate)` внутри цикла из 10 000 попыток по умолчанию передаёт `refresh=True`, заставляя `tqdm` полностью форматировать строку статуса и вычислять ширину Unicode-символов (`unicodedata.east_asian_width` — **924 700 вызовов**) на каждой попытке, а также запускать фоновый поток мониторинга `TMonitor` (пиковая аллокация на старте — **1 106.07 КБ**).

Фрагмент профиля `cProfile` (`collision.run_collision_brute`, 10 000 попыток):
```text
         3297401 function calls (3297281 primitive calls) in 6.617 seconds

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
    10064    1.828    0.000    3.068    0.000 std.py:464(format_meter)
   934764    0.589    0.000    1.098    0.000 utils.py:375(<genexpr>)
    20128    0.539    0.000    0.733    0.000 {method 'format' of 'str' objects}
   924700    0.509    0.000    0.509    0.000 {built-in method unicodedata.east_asian_width}
      2/1    0.233    0.117    6.489    6.489 collision.py:7(run_collision_brute)
    10000    0.216    0.000    5.648    0.001 std.py:1402(set_postfix)
```
На `set_postfix` уходило **5.648 с из 6.617 с (85.4% времени)**.

### 2. Посимвольная генерация кандидатов и лишние преобразования SHA-256 (`collision.py`, `gui.py`, `auth_no_salt.py`)
В `gui.BruteForceWorker.run` (100 000 попыток без `tqdm`) профайлер выявил два следующих узких места:
- Конструкция `"".join(random.choice(chars) for _ in range(length))` создавала 100 000 объектов-генераторов (**599 988 шагов `<genexpr>`**, **1 023 046 вызовов `getrandbits`**) и тратила **2.530 с (56% времени)**.
- Функция `check_password_no_salt` на каждой попытке выполняла `isinstance`, кодировала строку `.encode('utf-8')` и аллоцировала 64-символьную hex-строку `.hexdigest()` (**0.729 с** суммарно при **0.172 с** на сам `openssl_sha256`).

Фрагмент профиля `cProfile` (`gui.BruteForceWorker.run`, 100 000 попыток):
```text
         5423980 function calls in 4.517 seconds

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
   599988    0.793    0.000    1.398    0.000 random.py:245(_randbelow_with_getrandbits)
        1    0.704    0.704    4.517    4.517 gui.py:23(run)
   100000    0.543    0.000    2.530    0.000 {method 'join' of 'str' objects}
  1023046    0.408    0.000    0.408    0.000 {method 'getrandbits' of '_random.Random' objects}
   499988    0.404    0.000    1.734    0.000 random.py:347(choice)
   599988    0.252    0.000    1.986    0.000 gui.py:44(<genexpr>)
   100000    0.210    0.000    0.210    0.000 {method 'hexdigest' of '_hashlib.HASH' objects}
   100000    0.209    0.000    0.729    0.000 auth_no_salt.py:3(hash_function_no_salt)
```

---

## Выполненные оптимизации (коммит `50ed491`)
1. **Пакетное обновление UI/прогресс-бара**: в `collision.py` отключён фоновый поток `tqdm.monitor_interval = 0`, а обновление `set_postfix_str(..., refresh=False)` и `pbar.update(...)` выполняется раз на пакет из 500 попыток; в `gui.py` сигнал `progress_changed` отправляется с шагом 1% (100 раз вместо 1000).
2. **Пакетная байтовая генерация паролей**: посимвольный `random.choice` + генератор заменены на пакетную генерацию байтов через `random.randbytes` и C-метод `bytes.translate` с равномерным отсечением без modulo bias (`generate_candidate_batch`).
3. **Сравнение бинарных дайджестов SHA-256**: целевой хэш один раз декодируется через `bytes.fromhex` (`parse_stored_hash_no_salt`), а в цикле сравниваются 32-байтные `sha256(candidate_bytes).digest()` без кодирования `str -> bytes` и генерации `hexdigest()`.

---

## Результаты «до / после»

### Профиль после оптимизации
`collision.run_collision_brute` (10 000 попыток):
```text
         21007 function calls in 0.066 seconds

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
       20    0.026    0.001    0.064    0.003 collision.py:43(search_batch_no_salt)
    10000    0.021    0.000    0.021    0.000 {method 'digest' of '_hashlib.HASH' objects}
    10000    0.015    0.000    0.015    0.000 {built-in method _hashlib.openssl_sha256}
```

`gui.BruteForceWorker.run` (100 000 попыток):
```text
         201926 function calls in 0.565 seconds

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
      100    0.221    0.002    0.555    0.006 collision.py:43(search_batch_no_salt)
   100000    0.174    0.000    0.174    0.000 {method 'digest' of '_hashlib.HASH' objects}
   100000    0.149    0.000    0.149    0.000 {built-in method _hashlib.openssl_sha256}
```

### Сводная таблица метрик

| Сценарий и метрика | До оптимизации | После оптимизации | Улучшение |
| :--- | :---: | :---: | :---: |
| **CLI (10 000 попыток)** — реальное время в консоли | ~7.90 с (~1 250 поп./с) | ~0.024 с (~885 000 поп./с) | **~330× быстрее** |
| **CLI (10 000 попыток)** — чистое время (`perf_counter`, без I/O консоли) | 0.863 с | 0.015 с | **58× быстрее** |
| **CLI (10 000 попыток)** — время под `cProfile` | 6.617 с | 0.066 с | **100× быстрее** |
| **CLI (10 000 попыток)** — число вызовов функций (`ncalls`) | 3 297 401 | 21 007 | **в 157× меньше** |
| **CLI (10 000 попыток)** — пиковая память холодного старта (`tracemalloc`) | 1 106.07 КБ | 38.92 КБ (прогретый) / без `TMonitor` | **убран фоновый поток и лишние аллокации** |
| **GUI (100 000 попыток)** — чистое время (`perf_counter`) | 0.644 с | 0.123 с | **5.2× быстрее** |
| **GUI (100 000 попыток)** — время под `cProfile` | 4.517 с | 0.565 с | **8.0× быстрее** |
| **GUI (100 000 попыток)** — число вызовов функций (`ncalls`) | 5 423 980 | 201 926 | **в 26.9× меньше** |

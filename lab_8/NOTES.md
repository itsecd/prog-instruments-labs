# Лабораторная работа №8: Асинхронное программирование

## Выбранная задача

Из списка примеров в `lab_8/README.md` реализован **«Нагрузочный тестер для сайтов»** (`load_tester.py`) на `asyncio` + `aiohttp`.

## Архитектура асинхронного кода

- **Равномерная подача нагрузки (RPS pacing):** планирование отправки каждого запроса по монотонным часам `time.monotonic()` с `await asyncio.sleep(delay)` — не даёт накапливаться дрейфу интервала.
- **Ограничение параллельности:** `asyncio.Semaphore(concurrency)` и пул соединений `aiohttp.TCPConnector(limit=concurrency)`.
- **Асинхронные HTTP/HTTPS-запросы:** неблокирующий `aiohttp.ClientSession.get()` в задачах `asyncio.create_task(...)`.
- **Корректное завершение по `wait_timeout`:** `asyncio.wait(tasks, timeout=wait_timeout)` с отменой зависших задач (`task.cancel()` + `asyncio.gather(..., return_exceptions=True)`) и учётом их как `timeout_errors`.
- **Встроенный демо-сервер (`--demo`):** локальный `aiohttp.web` сервер с миксом ответов `200 OK`, `301 Redirect`, `500 Server Err` и медленных запросов для безопасной демонстрации без нагрузки на реальные сайты.
- **Аналитика:** расчёт `min / max / mean / median / p75 / p90 / p95 / p99`, распределение статус-кодов и опциональный экспорт отчёта в JSON (`--json-out`).

## Установка и запуск

```bash
cd lab_8
pip install -r requirements.txt

# Безопасный локальный демо-прогон
python load_tester.py --demo --rps 30 --duration 2 --wait-timeout 0.5

# Реальный запуск по любому URL
python load_tester.py --url https://example.com --rps 10 --duration 5 --wait-timeout 3 --json-out report.json

# Тесты
pytest -v
```

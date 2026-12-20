# Лабораторная работа №6: Модульное тестирование (`pytest`)

## Исходный проект

- **Название:** Racing-Car-Katas (Python)
- **Ссылка:** https://github.com/emilybache/Racing-Car-Katas/tree/main/Python
- **Включённые модули:**
  - `leaderboard.py` (`Driver`, `SelfDrivingCar`, `Race`, `Leaderboard`)
  - `sensor.py`, `tire_pressure_monitoring.py` (`Sensor`, `Alarm`)
  - `telemetry_client.py`, `telemetry_diagnostics.py` (`TelemetryClient`, `TelemetryDiagnostics`)

## Набор тестов (`test_racing_cars.py`)

- Используется **только `pytest`** (плюс стандартная библиотека `unittest.mock`).
- Написано **14 тестовых функций** (21 запущенный кейс с учётом параметризации).
- Применённые продвинутые техники:
  - `@pytest.fixture` для общих драйверов и таблицы лидерства;
  - `@pytest.mark.parametrize` для граничных значений давления, позиций гонки и невалидных входных строк;
  - `unittest.mock.patch` / `MagicMock` / `PropertyMock` для проверки последовательности вызовов и повторов подключения;
  - пользовательский стаб `StubSensor` для проверки «залипания» тревоги `Alarm`;
  - `monkeypatch` для детерминированного тестирования кода с `random`.

## Проверка (аналогично GitHub Actions `unit_testing.yml`)

Запуск из корня репозитория:

```bash
coverage erase
coverage run -m pytest
coverage report -m
```

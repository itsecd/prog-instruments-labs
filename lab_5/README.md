# Лабораторная работа №5: Логирование

## Файлы

- `lab_5/snake.py` — **исходная версия** скрипта (до настройки логирования): использовались только `print()` и `print(f"Произошла ошибка: {e}")` в `except`.
- `lab_5/snake_log.py` — **итоговая версия** с настроенным логированием.
- `lab_5/logging_config.json` — конфигурация логирования для `dictConfig`.

## Что изменено по сравнению с `snake.py`

1. Добавлены импорты `logging`, `logging.config`, `json`, `pathlib.Path`.
2. Добавлена функция `configure_logging()` — загружает `logging_config.json` и применяет `logging.config.dictConfig()`; уровень консольного хендлера переопределяется через `--log-level`.
3. Добавлен `AuditAdapter(logging.LoggerAdapter)` — реализация «авторского рецепта» из лекции: поля `user_id`, `key_id`, `ext_params` передаются через `extra`, формат аудит-лога: `asctime\tmessage\tuser_id\tkey_id\text_params`.
4. Созданы логгеры `snake` (основной) и `snake.audit` (аудит) с `propagate: false`.
5. Добавлен CLI-аргумент `--log-level` (выбор из `DEBUG/INFO/WARNING/ERROR/CRITICAL`).
6. Все `print()` заменены на вызовы логгера:
   - запуск приложения и CLI-аргументы → `logger.info` + `audit_logger.info("APP_STARTED", ...)`;
   - нормализация цветов → `logger.debug`;
   - недопустимые цвета → `logger.error` + `audit_logger.info("VALIDATION_ERROR", ...)`;
   - некорректный `total_count` → `logger.error` + `audit_logger.info("VALIDATION_ERROR", ...)`;
   - создание директории → `logger.info`;
   - распределение по цветам → одна самодостаточная запись `logger.info`;
   - старт/завершение скачивания по цвету → `logger.info` (до/после `crawler.crawl`) + `audit_logger.info("COLOR_DOWNLOAD_COMPLETED", ...)`;
   - создание CSV → `logger.info` + `audit_logger.info("ANNOTATION_CREATED", ...)`;
   - `ImageIterator` → `logger.debug` / `logger.warning`;
   - глобальный `except` → `logger.exception(...)` + `audit_logger.info("APP_FAILED", ...)`.
7. Сообщения переведены на английский, добавлены контекстные поля, метка времени — ISO8601 с миллисекундами (стандартный `asctime`).

## Настройка логирования (`logging_config.json`)

- **Консоль** — `StreamHandler`, формат `simple`, уровень задаётся через `--log-level` (по умолчанию `INFO`).
- **`snake_info.log`** — `RotatingFileHandler`, `INFO+`, формат `simple`.
- **`snake_errors.log`** — `RotatingFileHandler`, `ERROR+`, формат `extra` (с `filename`, `lineno`, `funcName`).
- **`snake_audit.log`** — `RotatingFileHandler`, `INFO+`, формат `audit` (через `\t`).
- Ротация: `maxBytes=1048576`, `backupCount=3`.

## Проверка

```bash
python lab_5/snake_log.py --help
python lab_5/snake_log.py -c pink -t 5
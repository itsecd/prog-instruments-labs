**_Исхдные файлы были использованы при составлении Code Review для лабораторной работы №2. В соответствии с замечаниями, которые были вынесены в той работе, выполнены следующие изменения:_**

### Устранение дублирования файлового ввода и вывода (нарушение DRY)

**Измененные файлы:** `cast5_ops.py`, `rsa_ops.py`

1. Удалены ручные вызовы `open(...).read()` / `open(...).write()` в функциях:
   `cast5_ops.encrypt_file_cast5`, `cast5_ops.decrypt_file_cast5`
   `rsa_ops.save_private_key`, `rsa_ops.save_public_key`, `rsa_ops.load_private_key`, `rsa_ops.load_public_key`
2. Вместо них добавлены вызовы из `file_utils.py` соответствующих функций `read_bytes` / `write_bytes`
3. Теперь `file_utils` - единый модуль обработки файлового ввода вывода, благодаря чему убрано дублирование обработки ошибок `OSError`.

### Универсальная загрузка данных

**Измененные файлы:** `file_utils.py`, `cast5_ops.py`, `rsa_ops.py`

1. Удалены дублирующиеся функции `_load_cast5_constants` и
   `_load_rsa_constants`.
2. Вместо них, в `file_utils.py` добавлена единая функция `load_constants(path)`, построенная поверх существующей `load_json`.
3. Модули `cast5_ops` и `rsa_ops` вызывают `load_constants()` и извлекают только нужные им ключи. Логика чтения JSON теперь в одном месте, что позволило упростить обработку исключений, а также убрать лишние `import json` из `cast5_ops.py` и `rsa_ops.py`.

### Перенос `load_settings` в `file_utils.py`

**Измененные файлы:** `main.py`, `file_utils.py`

1. Функция `load_settings` перенесена из `main.py` и в `file_utils.py` к другим вспомогательным функциям.
2. Константа `DEFAULT_SETTINGS_PATH` перенесена в `file_utils.py`

3. `main.py` теперь отвечает исключительно за сценарии заданные аргументами командной строки, а не за файловую обработку.

### Однобуквенные флаги в аргументах командной строки

**Измененные файлы:** `main.py`

1. `-gen` → `-g`
2. `-enc` → `-e`
3. `-dec` → `-d`

Длинные варианты (`--generation`, `--encryption`, `--decryption`)
сохранены. Это соответствует стандартной практике `argparse`
(короткие флаги - однобуквенные).

### Указаны типы данных для функций

**Измененные файлы:** `rsa_ops.py`

Добавлены аннотации типов для параметров и возвращаемых значений:

1. `generate_rsa_keys() -> tuple[rsa.RSAPrivateKey, rsa.RSAPublicKey]`
2. `save_private_key(private_key: rsa.RSAPrivateKey, path: str) -> None`
3. `save_public_key(public_key: rsa.RSAPublicKey, path: str) -> None`
4. `load_private_key(path: str) -> rsa.RSAPrivateKey`
5. `load_public_key(path: str) -> rsa.RSAPublicKey`
6. `encrypt_symmetric_key(key: bytes, public_key: rsa.RSAPublicKey) -> bytes`
7. `decrypt_symmetric_key(encrypted_key: bytes, private_key: rsa.RSAPrivateKey) -> bytes`

Указание типов данных делают функции более понятными, улучшают автодополнение в IDE и позволяют статическим анализаторам (mypy, pyright) находить ошибки до запуска.

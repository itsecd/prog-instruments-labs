# ЛР7. Профайлинг и оптимизация

## Исходный код

Гибридная криптосистема RSA-2048 + 3DES-CBC из ЛР6: `main.py`, `settings.py`,
`errors.py`, `io_utils.py`, `rsa_crypto.py`, `tdes_crypto.py`.

## Инструменты

Замер пиковой памяти через `tracemalloc`, профилирование CPU через `cProfile`.
Скрипт `profile_bench.py` создает файл заданного размера, шифрует и расшифровывает
его, выводит время и пик памяти.

Команды:

```
python profile_bench.py --size-mb 20
python profile_bench.py --size-mb 20 --cprofile
```

## До оптимизации

```
Файл: 20 МБ
Шифрование: 0.686 с, пик памяти 80.1 МБ
Дешифрование: 0.644 с, пик памяти 80.1 МБ
```

Фрагмент `cProfile` для шифрования:

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        1    0.619    0.619    0.619    0.619 {method 'update' of 'cryptography.hazmat.bindings._rust.openssl.ciphers.CipherContext' objects}
        1    0.016    0.016    0.016    0.016 {method 'write' of '_io.BufferedWriter' objects}
        1    0.010    0.010    0.660    0.660 .../lab_7/tdes_crypto.py:26(encrypt_file_3des)
        1    0.007    0.007    0.007    0.007 {method 'read' of '_io.BufferedReader' objects}
```

Основное время CPU занимает `CipherContext.update` внутри OpenSSL, эту часть
ускорить нельзя. Основное узкое место, которое можно устранить, - память:
функции `encrypt_file_3des` и `decrypt_file_3des` читают файл целиком через
`load_blob`, затем создают дополненную копию, шифртекст и буфер `iv + ciphertext`.
Пик памяти составляет около 4 размеров файла и растет линейно с его размером.

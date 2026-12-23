# ЛР6. Unit-тесты

## Исходный код

Гибридная криптосистема RSA + 3DES из моей ЛР1 по этому курсу (там она
доведена до ruff и pyright strict). Изначально это лабораторная №3 по основам
информационной безопасности: https://github.com/KhorevKirill/isb-2026/tree/lab3_var22

Модули: `settings.py` (проверка config.json), `errors.py` (исключения),
`io_utils.py` (файлы), `rsa_crypto.py`, `tdes_crypto.py`, `main.py` (режимы
`--gen`, `--enc`, `--dec` и аргументы командной строки).

## Тесты

Только pytest и стандартный `unittest.mock`. 35 тестовых функций (72 запуска с
учётом параметризации), покрытие кода 99%: не покрыта только строка
`if __name__ == "__main__"`.

| Файл | Что проверяется |
| --- | --- |
| `conftest.py` | фикстуры: пара RSA на всю сессию, фиксированный ключ 3DES, настройки и config.json во временном каталоге (`tmp_path`) |
| `tests/test_tdes_crypto.py` | длина ключа для 64/128/192 бит, отказ для неверных размеров, шифрование и расшифровка туда-обратно для пустого, короткого, кириллического и бинарного текста, формат шифртекста (IV + блоки), детерминизм при подменённом `os.urandom`, разные шифртексты при случайном IV, ошибка при неверном ключе без записи файла |
| `tests/test_rsa_crypto.py` | параметры генерации (`rsa.generate_private_key` подменён через `mock.patch`), OAEP туда-обратно, рандомизация OAEP, чужой ключ, сохранение и чтение PEM, мусор, не-RSA ключ (EC), отсутствующий файл |
| `tests/test_io_and_settings.py` | JSON с кириллицей, ошибки чтения, создание вложенных каталогов, ошибка ОС при записи (подмена `Path.open`), разбор настроек: верные, неверные типы, пропущенные поля, не объект |
| `tests/test_main.py` | диалог ввода путей (заглушка `input`), переопределение настроек аргументами, отказ парсера на неверных аргументах, порядок шагов генерации (все функции подменены одним `Mock`), полный цикл gen → enc → dec, `--key-size` через spy (`wraps=`), коды выхода и сообщения об ошибках |

Тесты сложнее простых ассертов:

* параметризация: `test_make_3des_key_length`, `test_make_3des_key_rejects_bad_size`,
  `test_encrypt_decrypt_roundtrip`, `test_wrap_unwrap_roundtrip`,
  `test_parse_settings_wrong_types`, `test_parse_settings_missing_field`,
  `test_apply_overrides`, `test_parser_rejects_bad_arguments` и др.;
* моки и стабы: `test_make_rsa_keys_parameters`, `test_fixed_iv_gives_same_ciphertext`,
  `test_decrypt_with_wrong_key_fails`, `test_write_errors_are_wrapped`,
  `test_generation_mode_order`, `test_main_key_size_override`,
  `test_prompt_paths_overrides_entered_paths`.

## Запуск

Из корня репозитория, как в GitHub Actions:

```
pip install -r lab_6/requirements.txt pytest coverage
coverage run -m pytest
coverage report
```

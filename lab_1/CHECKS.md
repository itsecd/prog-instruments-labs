# Проверка сборщика аудио

Из каталога lab_1 в активном окружении Python 3.13 с Node.js и Make выполните
```sh
python -m pip install -r requirements.txt
make fulltest
make precommit
```

Команда make format меняет файлы. make fullcheck запускает Ruff, проверку
форматирования и Pyright strict без изменения кода. Перед коммитом выполняется
fullcheck, перед отправкой добавляется pytest. Для обоих хуков оставьте окружение
активным. Проверки ограничены lab_1. Тесты работают без сети.

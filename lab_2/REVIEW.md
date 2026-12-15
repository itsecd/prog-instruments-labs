# Ревью системы регистрации и входа

Нуртынов Владислав Мансурович, группа 6313. Лабораторная работа №2.

Разобрал файл `task_manager.py`. Номера строк ведут к версии кода, которую я проверял.

## [Строка 6](https://github.com/vladnyry/prog-instruments-labs/blob/e9e799e5e62a88f7ac62ab4a1498d5612b339f39/lab_2/src/task_manager.py#L6) · `users_file = "users.json"`

Относительный путь `users.json` зависит от рабочей папки. Если запустить программу из другой папки, она будет искать данные в другом месте. Путь можно передавать в функции загрузки и сохранения, а по умолчанию брать `Path(__file__).with_name('users.json')` из `pathlib`.

## [Строка 9](https://github.com/vladnyry/prog-instruments-labs/blob/e9e799e5e62a88f7ac62ab4a1498d5612b339f39/lab_2/src/task_manager.py#L9) · `global users_file`

`global users_file` здесь лишний. Функция только читает значение переменной. В `save_users` ситуация такая же, а в `delete_user` переменная вообще не используется. Все три объявления `global` можно убрать.

## [Строка 10](https://github.com/vladnyry/prog-instruments-labs/blob/e9e799e5e62a88f7ac62ab4a1498d5612b339f39/lab_2/src/task_manager.py#L10) · `f = open(users_file, "r")`

Если при чтении или разборе JSON возникнет ошибка, до `f.close()` выполнение не дойдёт. Файл лучше открыть через `with`. Пример приведён ниже.

## [Строка 12](https://github.com/vladnyry/prog-instruments-labs/blob/e9e799e5e62a88f7ac62ab4a1498d5612b339f39/lab_2/src/task_manager.py#L12) · `users = json.loads(data)`

Если `users.json` ещё не создан, первая регистрация прервётся с `FileNotFoundError`. При отсутствии файла можно вернуть пустой список. Ошибку разбора JSON стоит показать отдельно, иначе при следующем сохранении можно потерять старые записи.

```python
try:
    with open(users_file, encoding='utf-8') as file:
        return json.load(file)
except FileNotFoundError:
    return []
```

## [Строка 18](https://github.com/vladnyry/prog-instruments-labs/blob/e9e799e5e62a88f7ac62ab4a1498d5612b339f39/lab_2/src/task_manager.py#L18) · `f = open(users_file, "w")`

Режим `w` сразу очищает файл. Если запись прервётся, старые данные уже потеряны. Лучше сначала записать список через `json.dump` во временный файл в той же папке, закрыть его и только потом заменить основной файл через `os.replace`.

## [Строка 23](https://github.com/vladnyry/prog-instruments-labs/blob/e9e799e5e62a88f7ac62ab4a1498d5612b339f39/lab_2/src/task_manager.py#L23) · `users = load_users()`

Сейчас можно зарегистрировать пользователя с именем из одних пробелов. До загрузки файла стоит убрать пробелы по краям имени и проверить обязательные поля. Для ошибки ввода нужно отдельное сообщение, потому что сейчас любой `False` выводится как «пользователь уже существует».

```python
username = username.strip()
if not username or not password or not email.strip():
    raise ValueError('Заполните все поля')
```
В `main` нужно перехватить `ValueError` и вывести его текст.

## [Строка 31](https://github.com/vladnyry/prog-instruments-labs/blob/e9e799e5e62a88f7ac62ab4a1498d5612b339f39/lab_2/src/task_manager.py#L31) · `user["password"] = password`

Пароль попадает в `users.json` в открытом виде. Лучше хранить хеш пароля с солью, например через `PasswordHasher` из `argon2-cffi`. При входе, смене пароля и удалении аккаунта нужно использовать `verify`, обрабатывать несовпадение и при смене сохранять новый хеш.

## [Строка 51](https://github.com/vladnyry/prog-instruments-labs/blob/e9e799e5e62a88f7ac62ab4a1498d5612b339f39/lab_2/src/task_manager.py#L51) · `for u in users:`

Поиск пользователя по имени повторяется в нескольких функциях. Его можно вынести отдельно. Тогда в `change_password` сначала проверяем, нашлась ли запись, и только потом проверяем старый пароль. Это уберёт лишнюю вложенность.

```python
def find_user(users, username):
    for user in users:
        if user['username'] == username:
            return user
    return None
```

## [Строка 79](https://github.com/vladnyry/prog-instruments-labs/blob/e9e799e5e62a88f7ac62ab4a1498d5612b339f39/lab_2/src/task_manager.py#L79) · `for i in range(len(users)):`

В цикле нужны и индекс для `pop`, и сама запись. С `enumerate` не придётся каждый раз писать `users[i]`.

```python
for i, user in enumerate(users):
    if user['username'] != username:
        continue
    # Дальше проверяем пароль и удаляем запись по индексу i.
```

## [Строка 101](https://github.com/vladnyry/prog-instruments-labs/blob/e9e799e5e62a88f7ac62ab4a1498d5612b339f39/lab_2/src/task_manager.py#L101) · `password = input("Password: ")`

При вводе через `input` пароль виден на экране. Для всех запросов пароля в меню лучше использовать `getpass`.

```python
from getpass import getpass

password = getpass('Введите пароль: ')
```

## [Строка 127](https://github.com/vladnyry/prog-instruments-labs/blob/e9e799e5e62a88f7ac62ab4a1498d5612b339f39/lab_2/src/task_manager.py#L127) · `info = get_user_info(username)`

В пункте 4 достаточно указать имя, чтобы увидеть чужую почту и роль. Стоит сначала подтвердить личность пользователя и передавать в `get_user_info` имя из подтверждённой учётной записи. При неудачном входе данные выводить нельзя.

## [Строка 139](https://github.com/vladnyry/prog-instruments-labs/blob/e9e799e5e62a88f7ac62ab4a1498d5612b339f39/lab_2/src/task_manager.py#L139) · `print("Failed!")`

Если ввести `6` или букву, программа завершится без объяснения. К общей цепочке `if/elif` стоит добавить `else` с подсказкой `Введите число от 1 до 5` и повторить запрос в цикле.

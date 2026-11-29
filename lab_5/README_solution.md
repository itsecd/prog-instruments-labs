# ЛР №5 — Логирование

## Существующий проект

Взята **готовая реализация файлового органайзера** из ЛР №9 (`lab_9/organizer/app.py`, `lab_9/organizer/config.py`) до добавления детального логирования. Исходные файлы сохранены в `lab_5/baseline/`. Изначально проект содержал более 100 строк Python-кода в двух модулях.

Новая реализация — в `lab_5/organizer/`; изменения в поведении органайзера не требуются. Базовые настройки YAML сохранены, пути демопримера адаптированы для ЛР №5.

## События и уровни логирования

| Событие | Уровень | Место |
|---|---|---|
| Запуск органайзера и путь источника | INFO | app.organize |
| Отсутствие директории источника | ERROR | app.organize |
| Неправильные пути source/destination | ERROR | app.organize |
| Пропуск каталога/символической ссылки | DEBUG | app.organize |
| Определение категории файла | DEBUG | app.organize |
| Пропуск при конфликте имени | INFO | app.organize |
| Переименование файла из-за конфликта | WARNING | app.organize |
| Предпросмотр операции (dry-run) | INFO | app.organize |
| Перемещение файла | INFO | app.organize |
| Ошибка перемещения с traceback | ERROR | app.organize |
| Итоговая статистика | INFO | app.organize |
| Загрузка конфигурации окружения | INFO | config.load_config |

Используется стандартный Python `logging`; формат и уровень задаются в `main()` / YAML. `LOGGER.exception()` сохраняет traceback при ошибке ввода/вывода.

## Запуск

Из корня репозитория:

```powershell
python -m pip install -r lab_5/requirements.txt
python -m pytest lab_5/tests -q
python -m lab_5.organizer.app --env dev
```

В конфиге `dev` включён dry-run: файлы не перемещаются. Для сравнения исходного и изменённого кода открывайте `lab_5/baseline/organizer/app.py` и `lab_5/organizer/app.py`.

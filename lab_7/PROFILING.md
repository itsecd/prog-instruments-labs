# Лабораторная работа №7: Профайлинг и оптимизация производительности

## Исходный проект

- **Название:** Racing-Car-Katas — TextConverter (Python)
- **Ссылка:** https://github.com/emilybache/Racing-Car-Katas/tree/main/Python/TextConverter
- **Модули:** `html_pages.py` (`HtmlPagesConverter`), `text_converter.py` (`UnicodeFileToHtmlTextConverter`).

## Методика профилирования

Скрипт [benchmark.py](benchmark.py) генерирует детерминированный временный файл на **100 000 строк** (100 страниц, разделители `PAGE_BREAK`, HTML-спецсимволы `<`, `>`, `&`, `"`, `'`) и замеряет:
- wall-clock время (`time.perf_counter`),
- пиковое потребление памяти (`tracemalloc`),
- горячие точки CPU и число вызовов функций (`cProfile` + `pstats`).

Полные отчёты:
- До оптимизации: [profiles/before_profile.txt](profiles/before_profile.txt)
- После оптимизации: [profiles/after_profile.txt](profiles/after_profile.txt)

## Найденные узкие места (из `before_profile.txt`)

1. **`TextIOWrapper.tell()` — 100 398 вызовов, 0.915 s (~40% времени CPU):**
   `HtmlPagesConverter.get_html_page()` вызывал `f.tell()` на каждой строке цикла, что заставляло Python-кодек сохранять и восстанавливать состояние UTF-8 декодера (`getstate` 299 848 раз, `setstate` 200 557 раз).
2. **Конкатенация строк в цикле (`html += ...`) в `convert_to_html()` — 0.729 s internal time:**
   повторное расширение результирующей строки (~9.2 MB) и отсутствие `with open(...)` (утечка файлового дескриптора).
3. **Построчный вызов `html.escape()` — 200 099 вызовов (1 000 495 вызовов `str.replace()`), 0.364 s:**
   оверхед вызова Python-функции на каждой строке вместо пакетной обработки в C.

## Внесённые оптимизации (отдельный коммит `perf(lab_7): ...`)

1. **`html_pages.py`:**
   - Индексация `PAGE_BREAK` в бинарном режиме (`"rb"`) через накопление `offset += len(raw_line)` — полный отказ от `TextIOWrapper.tell()` и избыточного `getstate`/`setstate`.
   - Чтение всей страницы одним вызовом `file.read(page_end - page_start)` и однократное `decode("utf-8")` + `html.escape()` на страницу.
   - Сборка HTML через `"<br />".join(...)` вместо `+=`.
2. **`text_converter.py`:**
   - Добавлен контекстный менеджер `with open(..., encoding="utf-8")`.
   - Чтение файла чанками по `CHUNK_LINES = 2000` строк: пакетный `html.escape()` (убирает сотни тысяч вызовов) при ограниченном расходе памяти, затем `"<br />".join(...)`.

## Результаты «до / после»

| Метрика | До (baseline) | После (optimized) | Изменение |
|---|---|---|---|
| Контрольная сумма `(full_len, pages_len)` | `(9190584, 9189000)` | `(9190584, 9189000)` | 100% идентично |
| Wall-clock время (с `tracemalloc`) | `4.0453 s` | `0.7224 s` | **5.6× быстрее** |
| CPU-время (`cProfile`) | `2.296 s` | `0.215 s` | **10.7× быстрее** |
| Всего вызовов функций | `2 703 572` | `403 963` | **6.7× меньше** |
| Вызовы `TextIOWrapper.tell()` | `100 398` (`0.915 s`) | `0` | **устранено** |
| Вызовы `html.escape()` | `200 099` (`0.364 s`) | `151` (`0.049 s`) | **1325× меньше** |
| Вызовы `str.replace()` | `1 000 495` (`0.208 s`) | `755` (`0.048 s`) | **1325× меньше** |
| `get_html_page()` (cumtime) | `1.299 s` | `0.069 s` | **18.8× быстрее** |
| `convert_to_html()` (cumtime) | `0.934 s` | `0.096 s` | **9.7× быстрее** |
| Пиковая память (`tracemalloc`) | `8.90 MiB` | `17.54 MiB` (после чанкинга; наивный `read()` давал `44.69 MiB`) | компромисс 2× RAM (список чанков + финальная строка) ради 10.7× CPU |

## Запуск тестов и бенчмарка

```bash
cd lab_7
pytest
python benchmark.py --label check
```

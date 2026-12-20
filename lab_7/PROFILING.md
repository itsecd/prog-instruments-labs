# Профилирование

За основу взял [решение задачи Коллатца](https://www.ivl-projecteuler.com/overview-of-problems/5-difficulty/problem-14). Код написал по описанию алгоритма автора, так как исходный файл из репозитория получить не удалось.

Проверял на Windows для чисел до 100000. Время замерял три раза, брал медиану. Для профилирования использовал cProfile, для замера памяти — tracemalloc.

Команда запуска: `python lab_7/profile_collatz.py`.

## До оптимизации

```text
Limit: 100000; result: 77031
Median time: 0.413350 s
         100004 function calls in 0.965 seconds

   Ordered by: internal time

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
    99999    0.948    0.000    0.948    0.000 collatz.py:1(collatz_length)
        1    0.014    0.014    0.962    0.962 collatz.py:14(<listcomp>)
        1    0.001    0.001    0.965    0.965 collatz.py:13(longest_collatz)
        1    0.001    0.001    0.001    0.001 {built-in method builtins.max}
        1    0.000    0.000    0.000    0.000 {method 'index' of 'list' objects}
        1    0.000    0.000    0.000    0.000 {method 'disable' of '_lsprof.Profiler' objects}


Peak Python allocations: 1580.23 KiB
```

## После оптимизации

```text
Limit: 100000; result: 77031
Median time: 0.036916 s
         200003 function calls in 0.107 seconds

   Ordered by: internal time

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
    99999    0.084    0.000    0.089    0.000 collatz.py:1(collatz_length)
        1    0.017    0.017    0.107    0.107 collatz.py:16(longest_collatz)
    99999    0.005    0.000    0.005    0.000 {built-in method builtins.len}
        2    0.001    0.001    0.001    0.001 {built-in method builtins.max}
        1    0.000    0.000    0.000    0.000 {method 'index' of 'list' objects}
        1    0.000    0.000    0.000    0.000 {method 'disable' of '_lsprof.Profiler' objects}


Peak Python allocations: 798.25 KiB
```

## Результат

Больше всего времени занимала функция `collatz_length`. Вместо повторного вычисления длины последовательности стал использовать уже найденные значения. Также заранее выделил список нужного размера.

| Показатель | До | После |
|---|---:|---:|
| Время выполнения, с | 0.413350 | 0.036916 |
| Пиковые выделения памяти Python, КиБ | 1580.23 | 798.25 |

Программа стала работать примерно в 11,2 раза быстрее, а пиковые выделения памяти уменьшились на 49,5%. В обоих случаях результат одинаковый — 77031.

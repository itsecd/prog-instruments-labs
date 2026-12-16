# Лаб.7 - профайлинг и оптимизация: отчёт «до / после»

## Объект
Анализ амплитуд аудиофайлов (моя лаб.4 по прикладному программированию):
`hoi.py` (`AudioProcessor.get_amplitude_statistics`) + `due.py`
(`DataFrameManager.add_amplitude_columns`).
Датасет: 60 синтетических WAV (6 s, 22050 Hz, mono, PCM16), генерируется `make_dataset.py`.

## Инструменты профайлинга
cProfile + pstats (CPU), tracemalloc (RAM), time.perf_counter (wall-time).
Запуск: `python profile_run.py --tag before|after`.
Сырые данные: `profiling/before.txt`, `profiling/after.txt`
(и `.prof`, открываются в snakeviz: `snakeviz profiling/before.prof`).

## Узкие места «до»
1. Разовый ленивый импорт librosa -> scipy.signal -> numba/llvmlite при первом
   `librosa.load`: ~52.7 s из 55.8 s (cumtime `_find_and_load` 52.748,
   `librosa.core.audio` 48.465, `scipy.signal` 28.349; tottime `_io.open_code` 14.878,
   `_imp.create_dynamic` 10.608, llvmlite ffi 1.847). Для WAV librosa не нужен.
2. 10 отдельных проходов `np.percentile`/`np.median` на файл:
   600 вызовов `ndarray.partition`, tottime 1.023 s.
3. Повторные `abs` / `square` / `max` / `min` над одним массивом.

## Оптимизации (отдельный коммит)
1. `soundfile.read` вместо `librosa.load` для WAV; librosa — только ленивый fallback.
2. Один `np.percentile(abs, [1,5,10,25,50,75,90,95,99])`; медиана = p50.
3. Кэш `abs`, `squared`, `rms`, `max`, `min` (каждое считается один раз).

## Результаты
| Метрика | До | После |
|---|---|---|
| wall-time, s | 55.809 | 0.872 |
| пик RAM, MB | 86.58 | 2.24 |
| вызовов функций | 2586463 | 35236 |
| partition: выз / s | 600 / 1.023 | 60 / 0.307 |
| get_amplitude_statistics (без разового импорта), s | ~2.96 | 0.702 |

## Корректность
Контрольная сумма результатов идентична до и после:
`fingerprint = (60, 0.0, 0.022583, 19.7743)`.

## Воспроизведение
python -m pip install -r requirements.txt
python make_dataset.py
python profile_run.py --tag before   # на оригинальном hoi.py
python profile_run.py --tag after    # на оптимизированном hoi.py
Замеры: Windows, Python 3.13, одна машина, один датасет.
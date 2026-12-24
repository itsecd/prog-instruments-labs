"""Бенчмарк для сравнения наивной и оптимизированной реализации."""

import cProfile
import pstats

from log_analyzer import LogRecord, baseline_report, build_report

dataset: list[LogRecord] = [
    {
        "path": f"api/v1/items/item{i % 200} details item{i % 70}",
        "query": f"item{i % 200}",
    }
    for i in range(2000)
]

outputs = []

for func in (baseline_report, build_report):
    profiler = cProfile.Profile()
    outputs.append(profiler.runcall(func, dataset))
    pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(8)

assert outputs[0] == outputs[1], "Результаты функций должны совпадать"
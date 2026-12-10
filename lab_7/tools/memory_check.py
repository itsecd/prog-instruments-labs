from pathlib import Path
import tracemalloc
from tennis_stats.baseline import count_wins_slow
from tennis_stats.optimized import count_wins_fast
from tennis_stats.sample_data import make_matches


def measure(func, matches):
    tracemalloc.start()
    func(matches)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return current / 1024, peak / 1024


def main():
    matches = make_matches()
    lines = ["Сравнение памяти (tracemalloc)", "Данные: 30 000 матчей, 600 игроков", ""]
    for label, func in [("До оптимизации", count_wins_slow), ("После оптимизации", count_wins_fast)]:
        current, peak = measure(func, matches)
        lines.append(f"{label}: текущая {current:.2f} KiB; пиковая {peak:.2f} KiB")
    report = "\n".join(lines) + "\n"
    print(report)
    out = Path(__file__).resolve().parents[1] / "reports" / "memory_results.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()

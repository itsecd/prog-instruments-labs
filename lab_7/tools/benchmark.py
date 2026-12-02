from pathlib import Path
import statistics
import timeit
from tennis_stats.baseline import count_wins_slow
from tennis_stats.optimized import count_wins_fast
from tennis_stats.sample_data import make_matches


def main():
    matches = make_matches()
    results = {}
    for label, func in [("До оптимизации", count_wins_slow), ("После оптимизации", count_wins_fast)]:
        results[label] = statistics.median(timeit.repeat(lambda: func(matches), repeat=5, number=1))
    before, after = results["До оптимизации"], results["После оптимизации"]
    report = (
        "Сравнение времени выполнения\n"
        "Данные: 30 000 матчей, 600 игроков; медиана из 5 запусков (timeit)\n\n"
        f"До оптимизации: {before:.6f} сек.\n"
        f"После оптимизации: {after:.6f} сек.\n"
        f"Ускорение: {before / after:.2f} раза\n"
    )
    print(report)
    out = Path(__file__).resolve().parents[1] / "reports" / "benchmark_results.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()

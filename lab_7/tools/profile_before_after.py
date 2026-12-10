from pathlib import Path
import cProfile
import pstats
from io import StringIO
from tennis_stats.baseline import count_wins_slow
from tennis_stats.optimized import count_wins_fast
from tennis_stats.sample_data import make_matches


def profile_one(name, func, matches, reports):
    profiler = cProfile.Profile()
    profiler.enable()
    func(matches)
    profiler.disable()
    profiler.dump_stats(reports / f"{name}.prof")
    stream = StringIO()
    pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(15)
    return f"\n===== {name} =====\n{stream.getvalue()}"


def main():
    reports = Path(__file__).resolve().parents[1] / "reports"
    reports.mkdir(exist_ok=True)
    matches = make_matches()
    text = profile_one("baseline", count_wins_slow, matches, reports)
    text += profile_one("optimized", count_wins_fast, matches, reports)
    (reports / "profile_report.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

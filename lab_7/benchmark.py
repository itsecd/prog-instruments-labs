import cProfile
import pstats

from processor import filter_suspicious_transactions, generate_data


def run_profiling():
    transactions, blacklist = generate_data()

    profiler = cProfile.Profile()
    profiler.enable()

    filter_suspicious_transactions(transactions, blacklist)

    profiler.disable()
    stats = pstats.Stats(profiler).sort_stats(pstats.SortKey.CUMULATIVE)
    stats.print_stats(10)


if __name__ == "__main__":
    run_profiling()

import cProfile
import pstats
import time
from io import StringIO

import fast
import slow

LIMIT = 30000


def measure(func, *args):
    start = time.perf_counter()
    result = func(*args)
    elapsed = time.perf_counter() - start
    return result, elapsed


def profile(func, *args):
    pr = cProfile.Profile()
    pr.enable()
    func(*args)
    pr.disable()
    stream = StringIO()
    stats = pstats.Stats(pr, stream=stream).sort_stats("cumulative")
    stats.print_stats(10)
    return stream.getvalue()


def main():
    print("=== Замер времени ===")
    _, t_slow = measure(slow.find_primes, LIMIT)
    _, t_fast = measure(fast.find_primes, LIMIT)
    print(f"slow.find_primes: {t_slow:.4f} s")
    print(f"fast.find_primes: {t_fast:.4f} s")
    print(f"Ускорение: {t_slow / t_fast:.1f}x")

    primes_slow = slow.find_primes(LIMIT)
    primes_fast = fast.find_primes(LIMIT)
    assert primes_slow == primes_fast, "Результаты должны совпадать"
    print("Результаты совпадают.")

    print("\n=== cProfile: slow ===")
    print(profile(slow.find_primes, LIMIT))

    print("\n=== cProfile: fast ===")
    print(profile(fast.find_primes, LIMIT))


if __name__ == "__main__":
    main()
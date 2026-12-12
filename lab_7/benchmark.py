import time
import baseline
import optimized

RECORDS = [{"name": "  Alice   Smith  ", "city": " New   York "} for _ in range(20000)]


def measure(module) -> float:
    start = time.perf_counter()
    module.process_records(RECORDS)
    return time.perf_counter() - start


if __name__ == "__main__":
    t_before = measure(baseline)
    t_after = measure(optimized)

    print(f"baseline:  {t_before:.4f}s")
    print(f"optimized: {t_after:.4f}s")
    print(f"speedup:   {t_before / t_after:.2f}x")
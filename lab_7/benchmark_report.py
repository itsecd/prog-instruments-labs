import argparse
import cProfile
import platform
import pstats
import random
import statistics
import timeit
import tracemalloc

from customer_report import OrderRecord, summarize_orders


def create_orders(count: int, customer_count: int) -> list[OrderRecord]:
    randomizer = random.Random(7)
    return [
        {
            "customer": f"customer{randomizer.randrange(customer_count)}@example.com",
            "status": "FAILED" if index % 20 == 0 else "COMPLETED",
            "total": randomizer.randrange(1, 5_000_000) / 100,
        }
        for index in range(count)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Профилирование сводки заказов")
    parser.add_argument("--orders", type=int, default=50_000)
    parser.add_argument("--customers", type=int, default=1_000)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if min(args.orders, args.customers, args.repeat) < 1:
        parser.error("Все параметры должны быть положительными")

    orders = create_orders(args.orders, args.customers)
    expected_count = sum(order["status"] == "COMPLETED" for order in orders)

    def run():
        return summarize_orders(orders)

    report = run()
    if sum(item.order_count for item in report.values()) != expected_count:
        raise RuntimeError("Число обработанных заказов не совпало")
    samples = timeit.repeat(run, repeat=args.repeat, number=1)

    with cProfile.Profile() as profiler:
        run()

    tracemalloc.start()
    try:
        measured_report = run()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    if measured_report != report:
        raise RuntimeError("Результат изменился между запусками")

    print(f"Python {platform.python_version()} | {platform.platform()}")
    print(f"Orders: {args.orders}, customers: {len(report)}, runs: {args.repeat}")
    print("Samples (s):", ", ".join(f"{sample:.4f}" for sample in samples))
    print(f"Median: {statistics.median(samples):.4f} s")
    print(f"Peak traced memory: {peak:,} bytes")
    pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(8)


if __name__ == "__main__":
    main()

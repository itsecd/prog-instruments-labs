import argparse
import asyncio
from urllib.parse import urlparse

from load_tester import LoadTester, print_report


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("значение должно быть больше нуля")
    return number


def non_negative_float(value: str) -> float:
    number = float(value)
    if number < 0:
        raise argparse.ArgumentTypeError("значение не может быть отрицательным")
    return number


def http_url(value: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise argparse.ArgumentTypeError(
            "укажите корректный URL, например https://example.com"
        )
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Асинхронный нагрузочный тестер HTTP/HTTPS-сайтов."
    )
    parser.add_argument("url", type=http_url, help="URL тестируемого сайта")
    parser.add_argument(
        "--rps",
        type=positive_int,
        required=True,
        help="количество запросов в секунду",
    )
    parser.add_argument(
        "--test-time",
        type=positive_int,
        required=True,
        help="длительность нагрузки в секундах",
    )
    parser.add_argument(
        "--wait-timeout",
        type=non_negative_float,
        default=5.0,
        help="время ожидания ответов после нагрузки в секундах (по умолчанию 5)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tester = LoadTester(
        url=args.url,
        rps=args.rps,
        test_time=args.test_time,
        wait_timeout=args.wait_timeout,
    )

    try:
        report = asyncio.run(tester.run())
    except KeyboardInterrupt:
        print("\nНагрузочное тестирование остановлено пользователем.")
        return

    print_report(report)


if __name__ == "__main__":
    main()

import math


def is_prime(n: int) -> bool:
    """Проверка на простоту с проверкой до sqrt(n) и шагом 6k±1."""
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


def find_primes(limit: int) -> list[int]:
    """Решето Эратосфена — O(n log log n)."""
    if limit < 2:
        return []
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, int(math.isqrt(limit)) + 1):
        if sieve[i]:
            sieve[i * i : limit + 1 : i] = b"\x00" * (
                ((limit - i * i) // i) + 1
            )
    return [i for i, flag in enumerate(sieve) if flag]


def sum_squares(numbers: list[int]) -> int:
    """Сумма квадратов через sum(generator) — меньше аллокаций."""
    return sum(n * n for n in numbers)


if __name__ == "__main__":
    primes = find_primes(30000)
    print(f"Найдено простых: {len(primes)}")
    print(f"Сумма квадратов: {sum_squares(primes)}")
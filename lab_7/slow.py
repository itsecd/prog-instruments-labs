def is_prime(n: int) -> bool:
    """Наивная проверка числа на простоту."""
    if n < 2:
        return False
    for i in range(2, n):
        if n % i == 0:
            return False
    return True


def find_primes(limit: int) -> list[int]:
    """Находит все простые числа до limit (наивно)."""
    result = []
    for n in range(2, limit + 1):
        if is_prime(n):
            result.append(n)
    return result


def sum_squares(numbers: list[int]) -> int:
    """Сумма квадратов (наивно, с лишними копиями)."""
    total = 0
    for n in numbers:
        total += n * n
    return total


if __name__ == "__main__":
    primes = find_primes(30000)
    print(f"Найдено простых: {len(primes)}")
    print(f"Сумма квадратов: {sum_squares(primes)}")
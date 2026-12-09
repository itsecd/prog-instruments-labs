def collatz_length(n):
    length = 1
    while n != 1:
        if n % 2 == 0:
            n //= 2
            length += 1
        else:
            n = (3 * n + 1) // 2
            length += 2
    return length


def longest_collatz(limit):
    lengths = [0] + [collatz_length(n) for n in range(1, limit)]
    return lengths.index(max(lengths))


if __name__ == "__main__":
    print(longest_collatz(1_000_000))

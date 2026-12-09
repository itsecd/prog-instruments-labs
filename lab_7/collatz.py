def collatz_length(n, lengths=None):
    length = 0
    limit = len(lengths) if lengths is not None else 0
    while n != 1:
        if n < limit and lengths[n]:
            return length + lengths[n]
        if n % 2 == 0:
            n //= 2
            length += 1
        else:
            n = (3 * n + 1) // 2
            length += 2
    return length + 1


def longest_collatz(limit):
    lengths = [0] * max(1, limit)
    for n in range(1, limit):
        lengths[n] = collatz_length(n, lengths)
    return lengths.index(max(lengths))


if __name__ == "__main__":
    print(longest_collatz(1_000_000))

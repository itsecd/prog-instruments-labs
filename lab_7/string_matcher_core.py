import multiprocessing as mp
from functools import partial


def naive_string_matcher(text: str, pattern: str) -> list[int]:
    n = len(text)
    m = len(pattern)
    indices: list[int] = []

    for start in range(n - m + 1):
        matched = True
        for offset in range(m):
            if text[start + offset] != pattern[offset]:
                matched = False
                break
        if matched:
            indices.append(start)

    return indices


def _check_match_at(
    text: str, pattern: str, pattern_len: int, start: int
) -> int | None:
    if pattern == text[start:start + pattern_len]:
        return start
    return None


def parallel_naive_string_matcher(text: str, pattern: str) -> list[int]:
    n = len(text)
    m = len(pattern)
    starts = list(range(n - m + 1))
    checker = partial(_check_match_at, text, pattern, m)

    with mp.Pool() as pool:
        results = pool.map(checker, starts)

    return [index for index in results if index is not None]
import multiprocessing as mp
import timeit
from functools import partial
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from string_matcher_core_aft import (
    naive_string_matcher,
    parallel_naive_string_matcher,
)


def _repeat_text(text: str, repeats: int) -> str:
    result = text
    for _ in range(repeats):
        result += text + text + text + text
    return result


def compare_sequential_and_parallel() -> None:
    cases = [
        ("A", A, a, 0),
        ("B", B, b, 5),
        ("C", C, c, 20),
        ("D", D, d, 50),
        ("E", E, e, 200),
        ("F", F, f, 100),
    ]

    print(
        "{:^20} {:^20} {:^30} {:^20}".format(
            "Text Length",
            "Pattern Length",
            "Sequential Time",
            "Parallel Time",
        )
    )

    for _, text, pattern, repeats in cases:
        expanded = _repeat_text(text, repeats)

        sequential_time = timeit.timeit(
            lambda t=expanded, p=pattern: naive_string_matcher(t, p),
            number=1,
        )
        parallel_time = timeit.timeit(
            lambda t=expanded, p=pattern: parallel_naive_string_matcher(t, p),
            number=1,
        )

        print(
            "{:^20} {:^20} {:^30} {:^10}".format(
                len(expanded),
                len(pattern),
                sequential_time,
                parallel_time,
            )
        )


A = "abczzzzzzzzzzzzabc"
a = "abc"

B = "aaaaaaaaaaaaaaabyeaaaaaaabaaabyaaaaaaaabyeaa"
b = "bye"

C = "000000000000000000000000000000000000000010000000000000001101010000000000000000000000000000000000000000000010"
c = "101"

D = "asdfdfjasdfiemnasdfhelloasdfjdahgehelasdfjdewyuiwerjoeruaniodgnioawieroaladhadhiadjfdahello"
d = "hello"

E = "3212312131223123"
e = "123"

F = "----------------------------------------------RG-------------------------------RG----RG-----------------------RR---------------------------------RG------------------------------------------------------------------RG-"
f = "RG"


if __name__ == "__main__":
    compare_sequential_and_parallel()
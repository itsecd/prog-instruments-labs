"""Profile the optimized frequency counter on reproducible input."""

import cProfile
import random

from lab_7.algorithms import count_optimized


if __name__ == "__main__":
    randomizer = random.Random(6311)
    data = [f"site-{randomizer.randrange(3000)}" for _ in range(30000)]
    cProfile.runctx("count_optimized(data)", globals(), {"data": data}, sort="cumtime")

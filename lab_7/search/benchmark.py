import cProfile
import pstats

from search import Row, analyze, field, words


def baseline(rows: list[Row]) -> list[Row]:
    queries = sorted({field(row, "query").casefold() for row in rows})
    result = []
    for q in queries:
        count = sum(q in words(field(row, "text")) for row in rows)
        result.append(dict(query=q, documents=count))
    return result


data = [
    dict(text=f"город улица дом{i % 200} дом{i % 70}", query=f"дом{i % 200}")
    for i in range(2000)
]
results = []
for function in (baseline, analyze):
    profile = cProfile.Profile()
    results.append(profile.runcall(function, data))
    pstats.Stats(profile).strip_dirs().sort_stats("cumulative").print_stats(8)
assert results[0] == results[1]
